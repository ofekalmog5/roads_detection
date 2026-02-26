from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.roads.dataset import RoadSegmentationDataset
from src.roads.model_factory import build_model, forward_logits, set_backbone_trainable


def set_batchnorm_eval(module: nn.Module) -> None:
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train road segmentation model on RGB orthoimagery")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with RGB GeoTIFF images")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with binary mask GeoTIFF images")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    if os.name == "nt":
        default_workers = 0
    else:
        default_workers = max(0, min(8, (os.cpu_count() or 4) - 1))
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3_resnet50"])
    parser.add_argument("--pretrained-backbone", action="store_true", help="Use pretrained weights (recommended for small datasets)")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3, help="Freeze pretrained backbone for first N epochs")
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Optional checkpoint to initialize/fine-tune from")
    parser.add_argument("--init-strict", action="store_true", help="Strict state_dict loading (default: partial/non-strict)")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/road_unet.pt"))
    return parser.parse_args()


def load_initial_checkpoint(model: nn.Module, checkpoint_path: Path, strict: bool) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    model_state = state["model_state"] if isinstance(state, dict) and "model_state" in state else state

    if strict:
        model.load_state_dict(model_state, strict=True)
        print(f"Loaded init checkpoint strictly: {checkpoint_path}")
        return

    current = model.state_dict()
    compatible = {
        key: value
        for key, value in model_state.items()
        if key in current and current[key].shape == value.shape
    }
    current.update(compatible)
    model.load_state_dict(current, strict=False)
    print(f"Loaded {len(compatible)} compatible tensors from init checkpoint: {checkpoint_path}")


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (denom + eps)
    return 1 - dice.mean()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    bce_loss: nn.Module,
    device: torch.device,
    freeze_batchnorm: bool = False,
) -> float:
    train_mode = optimizer is not None
    model.train(train_mode)
    if train_mode and freeze_batchnorm:
        model.apply(set_batchnorm_eval)

    running_loss = 0.0
    seen_samples = 0
    progress = tqdm(loader, leave=False)

    for images, masks in progress:
        images = images.to(device)
        masks = masks.to(device)

        with torch.set_grad_enabled(train_mode):
            try:
                logits = forward_logits(model, images)
            except ValueError as exc:
                message = str(exc)
                if "Expected more than 1 value per channel" not in message:
                    raise
                model.apply(set_batchnorm_eval)
                logits = forward_logits(model, images)
            loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_n = images.size(0)
        seen_samples += batch_n
        running_loss += loss.item() * batch_n
        progress.set_postfix(loss=f"{loss.item():.4f}")

    if seen_samples == 0:
        raise ValueError(
            "No batches were processed. Increase dataset size, reduce validation ratio, "
            "or lower batch size."
        )

    return running_loss / seen_samples


def main() -> None:
    args = parse_args()
    train_file = Path(__file__).resolve()
    print(f"Train script: {train_file} | mtime={train_file.stat().st_mtime}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "deeplabv3_resnet50" and args.batch_size < 2:
        raise ValueError(
            "DeepLabV3 requires --batch-size >= 2 during training (BatchNorm limitation). "
            "Use --batch-size 2+ or switch to --model unet for tiny-memory/tiny-data runs."
        )

    dataset = RoadSegmentationDataset(args.images_dir, args.masks_dir)
    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size

    if train_size < 2 and args.model == "deeplabv3_resnet50":
        raise ValueError(
            "DeepLabV3 requires at least 2 training samples per step (BatchNorm limitation). "
            "Add more data, reduce --val-ratio, or use --model unet for very small datasets."
        )

    train_set, val_set = random_split(dataset, [train_size, val_size])

    def make_loaders(num_workers: int) -> tuple[DataLoader, DataLoader]:
        persistent = num_workers > 0 and os.name != "nt"
        train_loader_local = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            persistent_workers=persistent,
        )
        val_loader_local = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=persistent,
        )
        return train_loader_local, val_loader_local

    effective_workers = args.num_workers
    train_loader, val_loader = make_loaders(effective_workers)

    model = build_model(args.model, pretrained_backbone=args.pretrained_backbone).to(device)
    if args.init_checkpoint is not None:
        load_initial_checkpoint(model, args.init_checkpoint, strict=args.init_strict)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce_loss = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    was_frozen = False
    for epoch in range(1, args.epochs + 1):
        if args.model == "deeplabv3_resnet50" and args.pretrained_backbone:
            should_freeze = epoch <= args.freeze_backbone_epochs
            set_backbone_trainable(model, trainable=not should_freeze)
            if should_freeze and not was_frozen:
                print(f"Backbone frozen for warmup ({args.freeze_backbone_epochs} epochs)")
                was_frozen = True
            if not should_freeze and was_frozen:
                print("Backbone unfrozen for full fine-tuning")
                was_frozen = False

        freeze_bn = args.model == "deeplabv3_resnet50"
        try:
            train_loss = run_epoch(model, train_loader, optimizer, bce_loss, device, freeze_batchnorm=freeze_bn)
            val_loss = run_epoch(model, val_loader, None, bce_loss, device)
        except RuntimeError as exc:
            message = str(exc)
            worker_crash = "DataLoader worker" in message or "Couldn't open shared event" in message
            if worker_crash and effective_workers > 0:
                print("DataLoader worker crash detected; retrying with --num-workers 0 for stability.")
                effective_workers = 0
                train_loader, val_loader = make_loaders(effective_workers)
                train_loss = run_epoch(model, train_loader, optimizer, bce_loss, device, freeze_batchnorm=freeze_bn)
                val_loss = run_epoch(model, val_loader, None, bce_loss, device)
            else:
                raise
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_name": args.model,
                },
                args.output,
            )
            print(f"Saved best model to {args.output}")


if __name__ == "__main__":
    main()
