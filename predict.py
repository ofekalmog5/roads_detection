from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import rasterio
import torch
from tqdm import tqdm

from src.roads.model_factory import build_model, forward_logits


def save_binary_mask(output_path: Path, binary_mask: np.ndarray, profile: dict) -> Path:
    try:
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(binary_mask, 1)
        return output_path
    except Exception as exc:
        message = str(exc).lower()
        if "permission denied" not in message:
            raise

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = output_path.with_name(f"{output_path.stem}_{timestamp}{output_path.suffix}")
        print(f"Warning: could not overwrite {output_path} (file may be open).")
        print(f"Saving to alternate path: {fallback}")
        with rasterio.open(fallback, "w", **profile) as dst:
            dst.write(binary_mask, 1)
        return fallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict road mask on georeferenced RGB orthoimage")
    parser.add_argument("--input", type=Path, required=True, help="Input RGB GeoTIFF")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output binary road mask GeoTIFF")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile size for sliding window")
    parser.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary mask")
    parser.add_argument("--num-threads", type=int, default=max(1, min(8, os.cpu_count() or 4)), help="CPU threads for inference")
    parser.add_argument("--output-prob", type=Path, default=None, help="Optional output probability GeoTIFF (float32 0..1)")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "unet", "deeplabv3_resnet50"], help="Model architecture; auto reads from checkpoint")
    return parser.parse_args()


def normalize_rgb(chw: np.ndarray) -> np.ndarray:
    image = np.transpose(chw, (1, 2, 0)).astype(np.float32)
    max_val = image.max() if image.max() > 0 else 1.0
    image = np.clip(image / max_val, 0.0, 1.0)
    return np.transpose(image, (2, 0, 1))


def generate_windows(height: int, width: int, tile_size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    stride = max(1, tile_size - overlap)
    windows: list[tuple[int, int, int, int]] = []

    for top in range(0, height, stride):
        for left in range(0, width, stride):
            bottom = min(top + tile_size, height)
            right = min(left + tile_size, width)
            top = max(0, bottom - tile_size)
            left = max(0, right - tile_size)
            windows.append((top, bottom, left, right))

    return sorted(set(windows))


def load_model(checkpoint: Path, device: torch.device, model_name: str) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location=device)
    selected_model = state.get("model_name", "unet") if model_name == "auto" else model_name
    
    # For prediction, never try to download pretrained weights
    # The checkpoint should contain the full trained model
    try:
        model = build_model(selected_model, pretrained_backbone=False).to(device)
    except Exception as e:
        print(f"Error building model: {e}")
        raise
    
    try:
        model.load_state_dict(state["model_state"])
    except Exception as e:
        print(f"Warning: Could not load full state dict: {e}")
        print("Attempting partial load...")
        # Try partial loading if shapes don't match
        model_state = model.state_dict()
        checkpoint_state = state["model_state"]
        for key in list(checkpoint_state.keys()):
            if key in model_state and model_state[key].shape != checkpoint_state[key].shape:
                print(f"Skipping {key} (shape mismatch)")
                del checkpoint_state[key]
        model.load_state_dict(checkpoint_state, strict=False)
    
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = max(1, int(args.num_threads))
        torch.set_num_threads(threads)
        print(f"Using CPU threads: {threads}")

    model = load_model(args.checkpoint, device, args.model)

    with rasterio.open(args.input) as src:
        profile = src.profile
        rgb = src.read([1, 2, 3])

    rgb = normalize_rgb(rgb)
    _, height, width = rgb.shape

    prob_sum = np.zeros((height, width), dtype=np.float32)
    prob_count = np.zeros((height, width), dtype=np.float32)

    windows = generate_windows(height, width, args.tile_size, args.overlap)

    with torch.no_grad():
        for top, bottom, left, right in tqdm(windows, desc="Inferring"):
            tile = rgb[:, top:bottom, left:right]
            tensor = torch.from_numpy(tile).unsqueeze(0).to(device)
            logits = forward_logits(model, tensor)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

            prob_sum[top:bottom, left:right] += probs
            prob_count[top:bottom, left:right] += 1.0

    mean_prob = prob_sum / np.maximum(prob_count, 1e-6)
    positive_mask = mean_prob >= args.threshold
    positive_pixels = int(np.count_nonzero(positive_mask))
    total_pixels = int(mean_prob.size)
    positive_ratio = (positive_pixels / max(total_pixels, 1)) * 100.0

    print(
        f"Prob stats: min={mean_prob.min():.4f}, max={mean_prob.max():.4f}, "
        f"mean={mean_prob.mean():.4f}, threshold={args.threshold:.2f}"
    )
    print(f"Positive pixels: {positive_pixels}/{total_pixels} ({positive_ratio:.3f}%)")
    if positive_pixels == 0:
        print("Warning: no road pixels detected. Try lowering --threshold (e.g. 0.3-0.4).")

    binary = positive_mask.astype(np.uint8) * 255

    profile.update(
        count=1,
        dtype=rasterio.uint8,
        compress="lzw",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved_path = save_binary_mask(args.output, binary, profile)
    print(f"Saved road mask: {saved_path}")

    if args.output_prob is not None:
        prob_profile = profile.copy()
        prob_profile.update(dtype=rasterio.float32)
        args.output_prob.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(args.output_prob, "w", **prob_profile) as dst:
            dst.write(mean_prob.astype(np.float32), 1)
        print(f"Saved probability map: {args.output_prob}")


if __name__ == "__main__":
    main()
