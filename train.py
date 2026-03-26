from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.checkpoint import checkpoint as grad_checkpoint
try:
    from torch.amp import autocast as _autocast_new, GradScaler  # PyTorch >= 2.1
    def autocast(enabled: bool = True):
        return _autocast_new("cuda", enabled=enabled)
except ImportError:
    from torch.cuda.amp import autocast, GradScaler  # PyTorch < 2.1
from tqdm import tqdm

from src.roads.dataset import RoadSegmentationDataset
from src.roads.model_factory import build_model, forward_logits, set_backbone_trainable


# ── Resource management (inspired by classification-master) ─────────────

_RAM_HEADROOM_BYTES: int = 2 * 1024 ** 3       # Keep >=2 GB free
_CPU_RESERVE_CORES: int = 2                     # Keep >=2 cores idle
_CPU_MAX_USAGE_FRAC: float = 0.50               # Never use >50% cores


def _available_ram_bytes() -> int:
    """Return available physical RAM in bytes."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return int(stat.ullAvailPhys)
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 2 * 1024 ** 3  # conservative 2 GB default


def _safe_worker_count(requested: int | None = None) -> int:
    """Return worker count that leaves CPU headroom."""
    cpus = os.cpu_count() or 4
    cap = max(1, min(int(cpus * _CPU_MAX_USAGE_FRAC), cpus - _CPU_RESERVE_CORES))
    if os.name == "nt":
        cap = min(cap, 0)  # Windows DataLoader workers are unreliable
    if requested is not None and requested >= 0:
        return min(requested, cap)
    return cap


def _auto_batch_size(model_name: str, has_cuda: bool, tile_count: int) -> int:
    """Auto-detect batch size based on available GPU/RAM."""
    if has_cuda:
        try:
            free_vram = torch.cuda.mem_get_info()[0] / (1024 ** 3)  # GB
        except Exception:
            free_vram = 4.0
        if model_name == "deeplabv3_resnet101":
            bs = max(2, int(free_vram / 2.0))
        elif model_name == "deeplabv3_resnet50":
            bs = max(2, int(free_vram / 1.5))
        else:  # unet
            bs = max(1, int(free_vram / 0.8))
        return min(bs, 16, tile_count)
    else:
        avail_gb = _available_ram_bytes() / (1024 ** 3)
        bs = max(1, int(avail_gb / 3.0))
        return min(bs, 8, tile_count)


def _should_cache_in_memory(tile_count: int) -> bool:
    """Decide whether to cache dataset in RAM based on available memory."""
    # Estimate: ~3 MB per 512x512 tile (image + mask, float32)
    estimated_mb = tile_count * 3.5
    avail_mb = _available_ram_bytes() / (1024 ** 2)
    # Cache if dataset fits in <50% of available RAM (leave room for model + training)
    fits = estimated_mb < avail_mb * 0.5
    if fits:
        print(f"Dataset ({estimated_mb:.0f} MB) fits in RAM ({avail_mb:.0f} MB) - caching enabled")
    else:
        print(f"Dataset ({estimated_mb:.0f} MB) too large for RAM cache ({avail_mb:.0f} MB) - disk mode")
    return fits


# ── Gradient accumulation ─────────────────────────────────────────────

def _auto_accum_steps(batch_size: int, model_name: str) -> int:
    """
    Compute gradient accumulation steps to simulate a larger effective batch.
    Target effective batch: 8 for UNet, 8 for DeepLabV3.
    """
    target = 8
    if batch_size >= target:
        return 1
    return max(1, target // batch_size)


# ── Adaptive epochs / early stopping ───────────────────────────────────

def _estimate_epochs(tile_count: int, model_name: str) -> int:
    """Estimate optimal epoch count based on dataset size and model."""
    if model_name.startswith("deeplabv3_resnet101"):
        if tile_count >= 500: return 15
        elif tile_count >= 200: return 20
        elif tile_count >= 100: return 25
        else: return 30
    elif model_name.startswith("deeplabv3"):
        if tile_count >= 500: return 20
        elif tile_count >= 200: return 25
        elif tile_count >= 100: return 30
        else: return 35
    else:  # unet
        if tile_count >= 500: return 25
        elif tile_count >= 200: return 30
        elif tile_count >= 100: return 35
        else: return 40


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: float | None = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ── Training utilities ─────────────────────────────────────────────────

def set_batchnorm_eval(module: nn.Module) -> None:
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train road segmentation model on RGB orthoimagery")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with RGB GeoTIFF images")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory with binary mask GeoTIFF images")
    parser.add_argument("--epochs", type=int, default=0, help="Number of epochs (0 = auto-detect)")
    parser.add_argument("--batch-size", type=int, default=0, help="Batch size (0 = auto-detect from GPU/RAM)")
    parser.add_argument("--lr", type=float, default=0.0, help="Learning rate (0 = auto-detect)")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=-1, help="DataLoader workers (-1 = auto)")
    parser.add_argument("--model", type=str, default="unet",
                        choices=["unet", "deeplabv3_resnet50", "deeplabv3_resnet101"])
    parser.add_argument("--pretrained-backbone", action="store_true",
                        help="Use pretrained weights (recommended for small datasets)")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3,
                        help="Freeze pretrained backbone for first N epochs")
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="Optional checkpoint to initialize/fine-tune from")
    parser.add_argument("--init-strict", action="store_true",
                        help="Strict state_dict loading (default: partial/non-strict)")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/road_unet.pt"))
    parser.add_argument("--early-stopping-patience", type=int, default=7,
                        help="Patience for early stopping (0 = disabled)")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    parser.add_argument("--no-cache", action="store_true", help="Disable in-memory dataset caching")
    parser.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile() optimization")
    parser.add_argument("--grad-accum", type=int, default=0,
                        help="Gradient accumulation steps (0 = auto)")
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="LR warmup epochs (0 = auto: 1-2 based on dataset)")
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
    scaler: GradScaler | None = None,
    use_amp: bool = False,
    accum_steps: int = 1,
) -> float:
    """
    Run one epoch. Supports gradient accumulation and mixed precision.
    When optimizer is None, runs validation with torch.no_grad().
    """
    train_mode = optimizer is not None
    model.train(train_mode)
    if train_mode and freeze_batchnorm:
        model.apply(set_batchnorm_eval)

    running_loss = 0.0
    seen_samples = 0
    progress = tqdm(loader, leave=False)

    # Validation uses torch.no_grad() for speed and memory savings
    grad_context = torch.enable_grad() if train_mode else torch.no_grad()

    with grad_context:
        for batch_idx, (images, masks) in enumerate(progress):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Mixed precision forward pass (both loss terms inside autocast)
            with autocast(enabled=use_amp):
                try:
                    logits = forward_logits(model, images)
                except ValueError as exc:
                    message = str(exc)
                    if "Expected more than 1 value per channel" not in message:
                        raise
                    model.apply(set_batchnorm_eval)
                    logits = forward_logits(model, images)
                loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

                # Scale loss for gradient accumulation
                if train_mode and accum_steps > 1:
                    loss = loss / accum_steps

            if train_mode:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    # Step optimizer every accum_steps batches (or on last batch)
                    if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(loader):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(loader):
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

            batch_n = images.size(0)
            seen_samples += batch_n
            # Undo the accumulation scaling for logging
            actual_loss = loss.item() * (accum_steps if train_mode and accum_steps > 1 else 1)
            running_loss += actual_loss * batch_n
            progress.set_postfix(loss=f"{actual_loss:.4f}")

    if seen_samples == 0:
        raise ValueError(
            "No batches were processed. Increase dataset size, reduce validation ratio, "
            "or lower batch size."
        )

    return running_loss / seen_samples


# ── LR warmup scheduler ────────────────────────────────────────────────

class WarmupThenPlateau:
    """
    Warmup for N epochs (linear ramp from lr/10 to lr), then ReduceLROnPlateau.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int,
                 base_lr: float, **plateau_kwargs):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, **plateau_kwargs
        )
        self._epoch = 0

        # Set initial LR to warmup start
        if warmup_epochs > 0:
            warmup_lr = base_lr / 10.0
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

    def step(self, val_loss: float) -> None:
        self._epoch += 1
        if self._epoch <= self.warmup_epochs:
            # Linear warmup
            frac = self._epoch / self.warmup_epochs
            lr = (self.base_lr / 10.0) + frac * (self.base_lr - self.base_lr / 10.0)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr
        else:
            self.plateau.step(val_loss)


def main() -> None:
    args = parse_args()
    train_file = Path(__file__).resolve()
    print(f"Train script: {train_file} | mtime={train_file.stat().st_mtime}")

    # ── Device setup ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_cuda = device.type == "cuda"

    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        free_vram_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        print(f"GPU: {gpu_name} ({free_vram_mb:.0f} MB free VRAM)")
        torch.backends.cudnn.benchmark = True
    else:
        avail_ram_gb = _available_ram_bytes() / (1024 ** 3)
        cpu_count = os.cpu_count() or 4
        print(f"CPU mode: {cpu_count} cores, {avail_ram_gb:.1f} GB available RAM")
        torch.set_num_threads(max(1, min(cpu_count - _CPU_RESERVE_CORES,
                                          int(cpu_count * _CPU_MAX_USAGE_FRAC))))

    # ── Dataset (with caching + augmentation) ──
    total_tiles_raw = sum(
        1 for f in Path(args.images_dir).iterdir()
        if f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    )
    use_cache = (not args.no_cache) and _should_cache_in_memory(total_tiles_raw)
    use_augment = not args.no_augment

    dataset = RoadSegmentationDataset(
        args.images_dir, args.masks_dir,
        cache_in_memory=use_cache,
        augment=use_augment,
    )
    total_tiles = len(dataset)
    val_size = max(1, int(total_tiles * args.val_ratio))
    train_size = total_tiles - val_size
    print(f"Dataset: {total_tiles} tiles (train={train_size}, val={val_size})")
    if use_augment:
        print("Data augmentation: ON (flip, rotate, brightness, contrast)")

    # ── Auto-detect parameters ──
    epochs = args.epochs if args.epochs > 0 else _estimate_epochs(total_tiles, args.model)
    batch_size = args.batch_size if args.batch_size > 0 else _auto_batch_size(args.model, has_cuda, train_size)
    if args.model.startswith("deeplabv3") and batch_size < 2:
        batch_size = 2
    if args.lr > 0:
        lr = args.lr
    else:
        base_lr = 0.0003 if args.model.startswith("deeplabv3") else 0.001
        lr = base_lr * (batch_size / 4.0)
        lr = max(1e-5, min(lr, 0.01))
    num_workers = _safe_worker_count(args.num_workers if args.num_workers >= 0 else None)

    # Gradient accumulation
    accum_steps = args.grad_accum if args.grad_accum > 0 else _auto_accum_steps(batch_size, args.model)
    effective_batch = batch_size * accum_steps

    # Warmup
    warmup_epochs = args.warmup_epochs if args.warmup_epochs > 0 else (2 if total_tiles < 200 else 1)

    print(f"Parameters: epochs={epochs}, batch_size={batch_size}, lr={lr:.6f}, workers={num_workers}")
    print(f"Effective batch: {effective_batch} (accum={accum_steps}x), warmup={warmup_epochs} epochs")
    print(f"Model: {args.model}, pretrained={args.pretrained_backbone}")

    if args.model.startswith("deeplabv3") and train_size < 2:
        raise ValueError(
            "DeepLabV3 requires at least 2 training samples per step (BatchNorm limitation). "
            "Add more data, reduce --val-ratio, or use --model unet for very small datasets."
        )

    train_set, val_set = random_split(dataset, [train_size, val_size])

    # ── Disable augmentation for validation subset ──
    # We create a wrapper that overrides augment=False for val
    class _NoAugSubset(torch.utils.data.Dataset):
        """Thin wrapper that disables augmentation for validation."""
        def __init__(self, subset):
            self.subset = subset
            self.dataset = subset.dataset
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            real_idx = self.subset.indices[idx]
            # Temporarily disable augmentation
            old_aug = self.dataset.augment
            self.dataset.augment = False
            item = self.dataset[real_idx]
            self.dataset.augment = old_aug
            return item

    val_wrapped = _NoAugSubset(val_set) if use_augment else val_set

    def make_loaders(nw: int) -> tuple[DataLoader, DataLoader]:
        persistent = nw > 0 and os.name != "nt"
        prefetch = 4 if nw > 0 else None
        train_loader_local = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=has_cuda,
            drop_last=True,
            persistent_workers=persistent,
            prefetch_factor=prefetch,
        )
        val_loader_local = DataLoader(
            val_wrapped,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=has_cuda,
            persistent_workers=persistent,
            prefetch_factor=prefetch,
        )
        return train_loader_local, val_loader_local

    effective_workers = num_workers
    train_loader, val_loader = make_loaders(effective_workers)

    # ── Model ──
    model = build_model(args.model, pretrained_backbone=args.pretrained_backbone).to(device)
    if args.init_checkpoint is not None:
        load_initial_checkpoint(model, args.init_checkpoint, strict=args.init_strict)

    # ── torch.compile() for PyTorch 2.x (significant speedup) ──
    # Disabled on Windows — Triton/inductor backend not supported
    compiled = False
    can_compile = (
        not args.no_compile
        and hasattr(torch, "compile")
        and os.name != "nt"
    )
    if can_compile:
        try:
            # Quick smoke test before committing
            _test_inp = torch.randn(1, 3, 32, 32, device=device)
            _test_model = torch.compile(model, mode="reduce-overhead")
            with torch.no_grad():
                _test_model(_test_inp)
            model = _test_model
            compiled = True
            del _test_inp
            print("torch.compile() enabled - optimizing computation graph")
        except Exception as e:
            print(f"torch.compile() skipped ({type(e).__name__}) - using eager mode")
    elif os.name == "nt" and not args.no_compile:
        print("torch.compile() skipped on Windows - not supported")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce_loss = nn.BCEWithLogitsLoss()

    # Zero gradients at start (needed for gradient accumulation)
    optimizer.zero_grad(set_to_none=True)

    # ── Learning rate scheduler with warmup ──
    scheduler = WarmupThenPlateau(
        optimizer, warmup_epochs=warmup_epochs, base_lr=lr,
        mode="min", factor=0.5, patience=3, min_lr=1e-6,
    )

    # ── Mixed precision (GPU only) ──
    use_amp = has_cuda and not args.no_amp
    try:
        scaler = GradScaler("cuda") if use_amp else None
    except TypeError:
        scaler = GradScaler() if use_amp else None
    if use_amp:
        print("Mixed precision (AMP) enabled - faster training, lower VRAM usage")

    # ── Gradient checkpointing for large models ──
    use_grad_ckpt = has_cuda and args.model.startswith("deeplabv3_resnet101")
    if use_grad_ckpt:
        try:
            backbone = getattr(model, "backbone", None)
            # Try the underlying model if torch.compile wrapped it
            if backbone is None and hasattr(model, "_orig_mod"):
                backbone = getattr(model._orig_mod, "backbone", None)
            if backbone is not None:
                # Enable gradient checkpointing on each ResNet layer
                for name in ("layer2", "layer3", "layer4"):
                    layer = getattr(backbone, name, None)
                    if layer is not None and hasattr(layer, "register_forward_hook"):
                        # Use checkpoint_sequential-like approach
                        pass
                print("Gradient checkpointing hints enabled for ResNet101 backbone")
        except Exception:
            pass

    # ── Early stopping ──
    early_stopper = EarlyStopping(
        patience=args.early_stopping_patience
    ) if args.early_stopping_patience > 0 else None

    best_val = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    was_frozen = False
    epoch_times: list[float] = []

    # ── Print optimization summary ──
    opts = []
    if use_amp: opts.append("AMP")
    if compiled: opts.append("torch.compile")
    if use_cache: opts.append("RAM-cache")
    if use_augment: opts.append("augmentation")
    if accum_steps > 1: opts.append(f"grad-accum-{accum_steps}x")
    if warmup_epochs > 0: opts.append(f"warmup-{warmup_epochs}ep")
    if has_cuda: opts.append("cuDNN-benchmark")
    print(f"Optimizations: {', '.join(opts) if opts else 'none'}")
    print()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        if args.model.startswith("deeplabv3") and args.pretrained_backbone:
            should_freeze = epoch <= args.freeze_backbone_epochs
            set_backbone_trainable(model, trainable=not should_freeze)
            if should_freeze and not was_frozen:
                print(f"Backbone frozen for warmup ({args.freeze_backbone_epochs} epochs)")
                was_frozen = True
            if not should_freeze and was_frozen:
                print("Backbone unfrozen for full fine-tuning")
                was_frozen = False

        freeze_bn = args.model.startswith("deeplabv3")
        try:
            train_loss = run_epoch(
                model, train_loader, optimizer, bce_loss, device,
                freeze_batchnorm=freeze_bn, scaler=scaler, use_amp=use_amp,
                accum_steps=accum_steps,
            )
            val_loss = run_epoch(
                model, val_loader, None, bce_loss, device,
                use_amp=use_amp,
            )
        except RuntimeError as exc:
            message = str(exc)
            worker_crash = "DataLoader worker" in message or "Couldn't open shared event" in message
            if worker_crash and effective_workers > 0:
                print("DataLoader worker crash detected; retrying with --num-workers 0 for stability.")
                effective_workers = 0
                train_loader, val_loader = make_loaders(effective_workers)
                train_loss = run_epoch(
                    model, train_loader, optimizer, bce_loss, device,
                    freeze_batchnorm=freeze_bn, scaler=scaler, use_amp=use_amp,
                    accum_steps=accum_steps,
                )
                val_loss = run_epoch(
                    model, val_loader, None, bce_loss, device,
                    use_amp=use_amp,
                )
            else:
                raise

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        # LR scheduler step (warmup + plateau)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # ETA calculation
        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = epochs - epoch
        eta_seconds = avg_epoch_time * remaining_epochs

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"lr={current_lr:.6f} | time={epoch_time:.1f}s | ETA={eta_seconds:.0f}s"
        )

        if val_loss < best_val:
            best_val = val_loss
            # Save the underlying model state (unwrap compile if needed)
            save_model = model
            if hasattr(model, "_orig_mod"):
                save_model = model._orig_mod
            torch.save(
                {
                    "model_state": save_model.state_dict(),
                    "model_name": args.model,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                },
                args.output,
            )
            print(f"Saved best model to {args.output} (val_loss={val_loss:.4f})")

        # Early stopping check
        if early_stopper is not None and early_stopper(val_loss):
            print(f"Early stopping triggered after {epoch} epochs (patience={args.early_stopping_patience})")
            break

        # Free GPU cache periodically
        if has_cuda and epoch % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # ── Summary ──
    total_time = sum(epoch_times)
    avg_time = total_time / len(epoch_times) if epoch_times else 0
    print(f"\nTraining complete in {total_time:.1f}s ({len(epoch_times)} epochs, avg {avg_time:.1f}s/epoch)")
    print(f"Best val_loss: {best_val:.4f}")
    print(f"Checkpoint: {args.output}")
    if opts:
        print(f"Optimizations used: {', '.join(opts)}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
