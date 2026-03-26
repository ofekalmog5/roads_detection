#!/usr/bin/env python
"""
Road Detection - Full Pipeline CLI
===================================

Runs the complete road detection pipeline in one command:
  1. Prepare Data  - tile orthophoto + shapefile -> images & masks
  2. Train          - train segmentation model on the tiles
  3. Predict        - run trained model on the orthophoto -> road mask

Minimal usage (auto-detects everything):
    python run_pipeline.py --ortho path/to/ortho.tif --shapefile path/to/roads.shp

Full control:
    python run_pipeline.py --ortho ortho.tif --shapefile roads.shp \
        --output-dir data/train --tile-size 512 --overlap 64 \
        --buffer 3.0 --buffer-mode attribute \
        --model deeplabv3_resnet50 --epochs 30 --batch-size 4 --lr 0.0003 \
        --checkpoint checkpoints/model.pt \
        --predict-output results/road_mask.tif --threshold 0.5

Help:
    python run_pipeline.py --help
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


# ── Utilities ─────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable


def _fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {sec}s"
    if m > 0:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _run(cmd: list[str], label: str) -> None:
    """Run a subprocess, streaming output in real-time. Abort on failure."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(SCRIPT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    for line in proc.stdout:
        print(line, end="", flush=True)

    rc = proc.wait()
    elapsed = time.time() - t0

    if rc != 0:
        print(f"\n[ERROR] {label} failed with exit code {rc}  ({_fmt_time(elapsed)})")
        sys.exit(rc)

    print(f"\n[OK] {label} completed in {_fmt_time(elapsed)}")


def _find_ortho_in_dir(path: Path) -> Path:
    """If the user passes a directory, find the first raster file inside it."""
    if not path.exists():
        print(f"[ERROR] Path not found: {path}")
        sys.exit(1)
    if path.is_file():
        return path
    raster_exts = {".tif", ".tiff", ".img", ".jp2", ".ecw"}
    for f in sorted(path.iterdir()):
        if f.suffix.lower() in raster_exts:
            print(f"  Auto-detected orthophoto: {f}")
            return f
    print(f"[ERROR] No raster file (.tif/.tiff/.img/.jp2/.ecw) found in {path}")
    sys.exit(1)


def _find_shapefile_in_dir(path: Path) -> Path:
    """If the user passes a directory, find the first .shp file inside it."""
    if not path.exists():
        print(f"[ERROR] Path not found: {path}")
        sys.exit(1)
    if path.is_file():
        return path
    for f in sorted(path.iterdir()):
        if f.suffix.lower() == ".shp":
            print(f"  Auto-detected shapefile: {f}")
            return f
    print(f"[ERROR] No .shp file found in {path}")
    sys.exit(1)


# ── Argument parsing ──────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Road Detection - run the full pipeline (prepare -> train -> predict) in one command.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Minimal - auto-detects all parameters:
  python run_pipeline.py --ortho ortho.tif --shapefile roads.shp

  # Specify output locations:
  python run_pipeline.py --ortho ortho.tif --shapefile roads.shp \\
      --output-dir data/train --checkpoint checkpoints/model.pt \\
      --predict-output results/mask.tif

  # Full control over training:
  python run_pipeline.py --ortho ortho.tif --shapefile roads.shp \\
      --model deeplabv3_resnet101 --epochs 50 --batch-size 8 --lr 0.0003

  # Run only specific steps:
  python run_pipeline.py --ortho ortho.tif --shapefile roads.shp --steps prepare,train
  python run_pipeline.py --ortho ortho.tif --shapefile roads.shp --steps predict \\
      --checkpoint checkpoints/existing_model.pt
        """,
    )

    # ── Required inputs ──
    req = p.add_argument_group("Required inputs")
    req.add_argument(
        "--ortho", type=Path, required=True,
        help="Path to orthophoto (GeoTIFF) or directory containing one",
    )
    req.add_argument(
        "--shapefile", type=Path, required=True,
        help="Path to road shapefile (.shp) or directory containing one",
    )

    # ── Pipeline control ──
    pipe = p.add_argument_group("Pipeline control")
    pipe.add_argument(
        "--steps", type=str, default="prepare,train,predict",
        help="Comma-separated steps to run: prepare,train,predict (default: all three)",
    )
    pipe.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory for tiles (default: data/train_<ortho_stem>)",
    )

    # ── Prepare Data parameters ──
    prep = p.add_argument_group("Prepare Data parameters")
    prep.add_argument("--tile-size", type=int, default=512, help="Tile size in pixels (default: 512)")
    prep.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels (default: 64)")
    prep.add_argument("--buffer", type=float, default=2.0, help="Fixed buffer width in meters (default: 2.0)")
    prep.add_argument(
        "--buffer-mode", type=str, default="attribute",
        choices=["fixed", "attribute", "field"],
        help="Buffer mode: fixed=constant width, attribute=auto from highway/lanes/width, field=user-specified column (default: attribute)",
    )
    prep.add_argument(
        "--buffer-field", type=str, default="",
        help="Attribute field name for buffer width when --buffer-mode=field",
    )
    prep.add_argument("--min-road-pixels", type=int, default=10, help="Min road pixels per tile (default: 10)")
    prep.add_argument("--empty-fraction", type=float, default=0.1, help="Fraction of empty tiles to keep (default: 0.1)")
    prep.add_argument("--prep-workers", type=int, default=4, help="Parallel workers for tiling (default: 4)")

    # ── Training parameters ──
    train = p.add_argument_group("Training parameters (0 = auto-detect)")
    train.add_argument(
        "--model", type=str, default="auto",
        choices=["auto", "unet", "deeplabv3_resnet50", "deeplabv3_resnet101"],
        help="Model architecture (default: auto - chosen from dataset size)",
    )
    train.add_argument("--epochs", type=int, default=0, help="Number of epochs, 0=auto (default: 0)")
    train.add_argument("--batch-size", type=int, default=0, help="Batch size, 0=auto from GPU/RAM (default: 0)")
    train.add_argument("--lr", type=float, default=0.0, help="Learning rate, 0=auto (default: 0)")
    train.add_argument("--num-workers", type=int, default=-1, help="DataLoader workers, -1=auto (default: -1)")
    train.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained backbone (default: True)")
    train.add_argument("--no-pretrained", action="store_true", help="Disable pretrained backbone")
    train.add_argument("--freeze-epochs", type=int, default=3, help="Freeze backbone for N epochs (default: 3)")
    train.add_argument("--early-stopping", type=int, default=7, help="Early stopping patience, 0=disabled (default: 7)")
    train.add_argument("--checkpoint", type=Path, default=None, help="Output checkpoint path (default: checkpoints/road_<model>.pt)")
    train.add_argument("--init-checkpoint", type=Path, default=None, help="Resume/fine-tune from existing checkpoint")
    train.add_argument("--no-cache", action="store_true", help="Disable in-memory dataset caching")
    train.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    train.add_argument("--no-compile", action="store_true", help="Disable torch.compile() optimization")

    # ── Prediction parameters ──
    pred = p.add_argument_group("Prediction parameters")
    pred.add_argument("--predict-output", type=Path, default=None, help="Output road mask path (default: results/<ortho_stem>_roads.tif)")
    pred.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary mask (default: 0.5)")
    pred.add_argument("--pred-tile-size", type=int, default=0, help="Tile size for prediction, 0=same as --tile-size (default: 0)")
    pred.add_argument("--pred-overlap", type=int, default=0, help="Overlap for prediction, 0=same as --overlap (default: 0)")

    return p


# ── Auto-detect model from dataset size ───────────────────────────────────

def _auto_model(images_dir: Path) -> str:
    """Pick model based on number of tiles."""
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    n = sum(1 for f in images_dir.iterdir() if f.suffix.lower() in exts)
    if n < 40:
        return "unet"
    elif n < 200:
        return "deeplabv3_resnet50"
    else:
        return "deeplabv3_resnet101"


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    steps = [s.strip().lower() for s in args.steps.split(",")]
    valid_steps = {"prepare", "train", "predict"}
    for s in steps:
        if s not in valid_steps:
            parser.error(f"Unknown step '{s}'. Valid steps: {', '.join(sorted(valid_steps))}")

    # ── Resolve paths ──
    ortho_path = _find_ortho_in_dir(args.ortho)
    shp_path = _find_shapefile_in_dir(args.shapefile)
    ortho_stem = ortho_path.stem

    output_dir = args.output_dir or Path(f"data/train_{ortho_stem}")
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"

    model_name = args.model
    use_pretrained = args.pretrained and not args.no_pretrained

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = Path(f"checkpoints/road_{ortho_stem}.pt")

    predict_output = args.predict_output
    if predict_output is None:
        predict_output = Path(f"results/{ortho_stem}_roads.tif")

    pred_tile = args.pred_tile_size if args.pred_tile_size > 0 else args.tile_size
    pred_overlap = args.pred_overlap if args.pred_overlap > 0 else args.overlap

    # ── Print plan ──
    print()
    print("=" * 60)
    print("  Road Detection Pipeline")
    print("=" * 60)
    print(f"  Orthophoto:   {ortho_path}")
    print(f"  Shapefile:    {shp_path}")
    print(f"  Steps:        {' -> '.join(steps)}")
    print(f"  Tiles dir:    {output_dir}")
    print(f"  Checkpoint:   {checkpoint}")
    print(f"  Prediction:   {predict_output}")
    print(f"  Tile size:    {args.tile_size}  |  Overlap: {args.overlap}")
    print(f"  Buffer:       {args.buffer}m ({args.buffer_mode})")
    if model_name != "auto":
        print(f"  Model:        {model_name}")
    else:
        print(f"  Model:        auto (will be chosen after tiling)")
    if args.epochs > 0:
        print(f"  Epochs:       {args.epochs}")
    else:
        print(f"  Epochs:       auto")
    if args.batch_size > 0:
        print(f"  Batch size:   {args.batch_size}")
    else:
        print(f"  Batch size:   auto")
    print("=" * 60)

    pipeline_start = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 1 - Prepare Data
    # ═══════════════════════════════════════════════════════════════════════
    if "prepare" in steps:
        cmd = [
            PYTHON, str(SCRIPT_DIR / "prepare_data.py"),
            "--ortho", str(ortho_path),
            "--shapefile", str(shp_path),
            "--output-dir", str(output_dir),
            "--tile-size", str(args.tile_size),
            "--overlap", str(args.overlap),
            "--buffer", str(args.buffer),
            "--buffer-mode", args.buffer_mode,
            "--min-road-pixels", str(args.min_road_pixels),
            "--include-empty", str(args.empty_fraction),
            "--workers", str(args.prep_workers),
        ]
        if args.buffer_field:
            cmd.extend(["--buffer-field", args.buffer_field])

        _run(cmd, "Step 1/3 - Prepare Data (tiling orthophoto + creating masks)")

        # Verify output
        if not images_dir.exists() or not masks_dir.exists():
            print(f"[ERROR] Expected output directories not found:")
            print(f"  images: {images_dir}")
            print(f"  masks:  {masks_dir}")
            sys.exit(1)

        n_images = sum(1 for f in images_dir.iterdir() if f.is_file())
        n_masks = sum(1 for f in masks_dir.iterdir() if f.is_file())
        print(f"\n  Tiles created: {n_images} images, {n_masks} masks")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 2 - Train
    # ═══════════════════════════════════════════════════════════════════════
    if "train" in steps:
        if not images_dir.exists() or not masks_dir.exists():
            print(f"[ERROR] Training directories not found. Run 'prepare' step first.")
            print(f"  images: {images_dir}")
            print(f"  masks:  {masks_dir}")
            sys.exit(1)

        # Auto-detect model if needed
        if model_name == "auto":
            model_name = _auto_model(images_dir)
            print(f"\n  Auto-selected model: {model_name}")

        cmd = [
            PYTHON, str(SCRIPT_DIR / "train.py"),
            "--images-dir", str(images_dir),
            "--masks-dir", str(masks_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--num-workers", str(args.num_workers),
            "--model", model_name,
            "--freeze-backbone-epochs", str(args.freeze_epochs),
            "--early-stopping-patience", str(args.early_stopping),
            "--output", str(checkpoint),
        ]
        if use_pretrained:
            cmd.append("--pretrained-backbone")
        if args.init_checkpoint:
            cmd.extend(["--init-checkpoint", str(args.init_checkpoint)])
        if args.no_cache:
            cmd.append("--no-cache")
        if args.no_augment:
            cmd.append("--no-augment")
        if args.no_compile:
            cmd.append("--no-compile")

        _run(cmd, "Step 2/3 - Train Model")

        if not checkpoint.exists():
            print(f"[ERROR] Checkpoint not created at {checkpoint}")
            sys.exit(1)
        size_mb = checkpoint.stat().st_size / (1024 * 1024)
        print(f"\n  Checkpoint saved: {checkpoint} ({size_mb:.1f} MB)")

    # ═══════════════════════════════════════════════════════════════════════
    # STEP 3 - Predict
    # ═══════════════════════════════════════════════════════════════════════
    if "predict" in steps:
        if not checkpoint.exists():
            print(f"[ERROR] Checkpoint not found: {checkpoint}")
            print(f"  Run 'train' step first, or provide --checkpoint path.")
            sys.exit(1)

        predict_output.parent.mkdir(parents=True, exist_ok=True)

        # Detect model name from checkpoint if available
        pred_model = model_name if model_name != "auto" else "auto"

        cmd = [
            PYTHON, str(SCRIPT_DIR / "predict.py"),
            "--input", str(ortho_path),
            "--checkpoint", str(checkpoint),
            "--output", str(predict_output),
            "--tile-size", str(pred_tile),
            "--overlap", str(pred_overlap),
            "--threshold", str(args.threshold),
            "--model", pred_model,
        ]

        _run(cmd, "Step 3/3 - Predict Road Mask")

        if predict_output.exists():
            size_mb = predict_output.stat().st_size / (1024 * 1024)
            print(f"\n  Road mask saved: {predict_output} ({size_mb:.1f} MB)")
        else:
            print(f"[WARNING] Expected output not found at {predict_output}")

    # ═══════════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════════
    total = time.time() - pipeline_start
    print()
    print("=" * 60)
    print(f"  Pipeline complete!  Total time: {_fmt_time(total)}")
    print("=" * 60)
    print()
    if "prepare" in steps:
        print(f"  Tiles:       {output_dir}")
    if "train" in steps:
        print(f"  Checkpoint:  {checkpoint}")
    if "predict" in steps:
        print(f"  Road mask:   {predict_output}")
    print()


if __name__ == "__main__":
    main()
