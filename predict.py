from __future__ import annotations

import argparse
import gc
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

from src.roads.model_factory import build_model, forward_logits


# ── Resource management ────────────────────────────────────────────────

_CPU_RESERVE_CORES: int = 2
_CPU_MAX_USAGE_FRAC: float = 0.50


def _safe_worker_count(requested: int | None = None) -> int:
    cpus = os.cpu_count() or 4
    cap = max(1, min(int(cpus * _CPU_MAX_USAGE_FRAC), cpus - _CPU_RESERVE_CORES))
    if requested is not None and requested > 0:
        return min(requested, cap)
    return cap


def _auto_tile_batch(has_cuda: bool, tile_size: int) -> int:
    """How many tiles to batch together for GPU inference."""
    if not has_cuda:
        return 1
    try:
        free_vram = torch.cuda.mem_get_info()[0] / (1024 ** 3)
    except Exception:
        free_vram = 4.0
    # Rough estimate: each tile needs ~tile_size^2 * 3 * 4 bytes * 2 (fwd+bwd)
    tile_mem_gb = (tile_size ** 2 * 3 * 4 * 2) / (1024 ** 3)
    batch = max(1, int(free_vram * 0.6 / max(tile_mem_gb, 0.001)))
    return min(batch, 16)


# ── File I/O ───────────────────────────────────────────────────────────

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
    parser.add_argument("--num-threads", type=int, default=-1, help="CPU threads (-1 = auto)")
    parser.add_argument("--output-prob", type=Path, default=None, help="Optional output probability GeoTIFF")
    parser.add_argument("--model", type=str, default="auto",
                        choices=["auto", "unet", "deeplabv3_resnet50", "deeplabv3_resnet101"])
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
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

    # ── Device setup ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_cuda = device.type == "cuda"

    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        free_vram_mb = torch.cuda.mem_get_info()[0] / (1024 ** 2)
        print(f"GPU: {gpu_name} ({free_vram_mb:.0f} MB free VRAM)")
        torch.backends.cudnn.benchmark = True
    else:
        threads = _safe_worker_count(args.num_threads if args.num_threads > 0 else None)
        torch.set_num_threads(threads)
        print(f"CPU mode: {threads} threads")

    # Mixed precision
    use_amp = has_cuda and not args.no_amp
    if use_amp:
        print("Mixed precision (AMP) enabled for faster inference")

    model = load_model(args.checkpoint, device, args.model)

    # ── Read input raster ──
    print(f"Reading input: {args.input}")
    with rasterio.open(args.input) as src:
        profile = src.profile
        rgb = src.read([1, 2, 3])

    rgb = normalize_rgb(rgb)
    _, height, width = rgb.shape
    print(f"Image: {width}x{height} pixels")

    prob_sum = np.zeros((height, width), dtype=np.float32)
    prob_count = np.zeros((height, width), dtype=np.float32)

    windows = generate_windows(height, width, args.tile_size, args.overlap)
    tile_batch_size = _auto_tile_batch(has_cuda, args.tile_size)
    print(f"Inference: {len(windows)} tiles, batch_size={tile_batch_size}")

    # ── Batched inference with mixed precision ──
    with torch.no_grad():
        for i in tqdm(range(0, len(windows), tile_batch_size), desc="Inferring"):
            batch_windows = windows[i: i + tile_batch_size]
            tiles = []
            for top, bottom, left, right in batch_windows:
                tiles.append(rgb[:, top:bottom, left:right])

            batch_tensor = torch.stack([torch.from_numpy(t) for t in tiles]).to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                logits = forward_logits(model, batch_tensor)
                probs_batch = torch.sigmoid(logits)[:, 0].cpu().numpy()

            for j, (top, bottom, left, right) in enumerate(batch_windows):
                prob_sum[top:bottom, left:right] += probs_batch[j]
                prob_count[top:bottom, left:right] += 1.0

            # Free GPU memory periodically
            if has_cuda and i % (tile_batch_size * 20) == 0:
                torch.cuda.empty_cache()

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

    # Save output (use thread for parallel I/O if both outputs needed)
    saved_path = save_binary_mask(args.output, binary, profile)
    print(f"Saved road mask: {saved_path}")

    if args.output_prob is not None:
        prob_profile = profile.copy()
        prob_profile.update(dtype=rasterio.float32)
        args.output_prob.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(args.output_prob, "w", **prob_profile) as dst:
            dst.write(mean_prob.astype(np.float32), 1)
        print(f"Saved probability map: {args.output_prob}")

    # Cleanup
    if has_cuda:
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
