"""
FastAPI backend for Road Detection application.

Mirrors the tkinter app functionality (Prepare Data, Train, Predict)
with SSE progress streaming, similar to classification-master.
"""
from __future__ import annotations

import sys
import os
import re
import io
import asyncio
import threading
import subprocess
import uuid
from pathlib import Path
from queue import Queue, Empty
from typing import Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from PIL import Image, ImageDraw
import torch

# ─── Constants ────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_EXE = sys.executable

# ─── SSE progress infrastructure ─────────────────────────────────────────

_PROGRESS_QUEUES: Dict[str, Queue] = {}
_CANCEL_FLAGS: Dict[str, bool] = {}
_PROCESSES: Dict[str, subprocess.Popen] = {}


def _parse_tqdm_line(line: str) -> Optional[dict]:
    """Extract percentage and counts from tqdm output like '  45%|...| 23/50 ...'."""
    m = re.search(r'(\d+)%\|', line)
    if not m:
        return None
    pct = float(m.group(1))
    # Try to extract done/total counts  e.g. "| 23/50 ["
    counts = re.search(r'\|\s*(\d+)/(\d+)\s', line)
    done = int(counts.group(1)) if counts else None
    total = int(counts.group(2)) if counts else None
    return {"pct": pct, "done": done, "total": total}


def _parse_epoch_line(line: str) -> Optional[dict]:
    """Parse epoch lines like:
    Epoch 003 | train_loss=0.1234 | val_loss=0.5678 | lr=0.000300 | time=12.3s | ETA=345s
    """
    # Full format with lr/time/ETA
    m = re.match(
        r'Epoch\s+(\d+)\s*\|\s*train_loss=([\d.]+)\s*\|\s*val_loss=([\d.]+)'
        r'(?:\s*\|\s*lr=([\d.]+))?'
        r'(?:\s*\|\s*time=([\d.]+)s)?'
        r'(?:\s*\|\s*ETA=([\d.]+)s)?',
        line,
    )
    if m:
        result = {
            "epoch": int(m.group(1)),
            "trainLoss": float(m.group(2)),
            "valLoss": float(m.group(3)),
        }
        if m.group(4):
            result["lr"] = float(m.group(4))
        if m.group(5):
            result["epochTime"] = float(m.group(5))
        if m.group(6):
            result["eta"] = float(m.group(6))
        return result
    # Partial match
    m2 = re.match(r'Epoch\s+(\d+)', line)
    if m2:
        return {"epoch": int(m2.group(1))}
    return None


def _run_subprocess(
    task_id: str,
    command: list[str],
    phase_name: str,
    total_epochs: int = 0,
    is_training: bool = False,
) -> dict:
    """Run a subprocess, parse stdout for progress, and push events to SSE queue."""
    queue: Queue = Queue()
    _PROGRESS_QUEUES[task_id] = queue

    output_lines: list[str] = []
    # Track training state across lines
    current_epoch = 0
    latest_train_loss: Optional[float] = None
    latest_val_loss: Optional[float] = None
    is_training_phase = is_training or total_epochs > 0

    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        _PROCESSES[task_id] = proc

        for line in proc.stdout:
            line = line.rstrip("\n\r")
            output_lines.append(line)

            if _CANCEL_FLAGS.get(task_id):
                proc.terminate()
                _CANCEL_FLAGS.pop(task_id, None)
                queue.put({"phase": "Cancelled", "done": 0, "total": 100})
                queue.put(None)
                return {"status": "cancelled", "message": "Task cancelled by user"}

            if is_training_phase:
                # Parse auto-detected parameters line:
                # "Parameters: epochs=25, batch_size=4, lr=0.000300, workers=0"
                param_match = re.match(
                    r'Parameters:\s*epochs=(\d+),\s*batch_size=(\d+),\s*lr=([\d.]+),\s*workers=(\d+)',
                    line,
                )
                if param_match:
                    detected_epochs = int(param_match.group(1))
                    detected_bs = int(param_match.group(2))
                    detected_lr = float(param_match.group(3))
                    detected_workers = int(param_match.group(4))
                    # Update total_epochs if it was 0 (auto)
                    if total_epochs == 0:
                        total_epochs = detected_epochs
                    queue.put({
                        "phase": "Initializing",
                        "done": 0,
                        "total": 100,
                        "totalEpochs": detected_epochs,
                        "message": f"Auto-detected: epochs={detected_epochs}, batch={detected_bs}, lr={detected_lr:.6f}, workers={detected_workers}",
                        "autoParams": {
                            "epochs": detected_epochs,
                            "batchSize": detected_bs,
                            "lr": detected_lr,
                            "workers": detected_workers,
                        },
                    })
                    continue

                # Check for epoch completion line: "Epoch 003 | train_loss=... | val_loss=..."
                epoch_info = _parse_epoch_line(line)
                if epoch_info and "trainLoss" in epoch_info:
                    current_epoch = epoch_info["epoch"]
                    latest_train_loss = epoch_info.get("trainLoss")
                    latest_val_loss = epoch_info.get("valLoss")
                    overall_pct = min(99.0, (current_epoch / max(1, total_epochs)) * 100.0) if total_epochs > 0 else min(99.0, float(current_epoch))
                    evt = {
                        "phase": phase_name,
                        "done": round(overall_pct, 1),
                        "total": 100,
                        "epoch": current_epoch,
                        "totalEpochs": total_epochs,
                        "trainLoss": latest_train_loss,
                        "valLoss": latest_val_loss,
                    }
                    te_display = total_epochs if total_epochs > 0 else "?"
                    msg = f"Epoch {current_epoch}/{te_display} — loss={latest_train_loss:.4f}, val={latest_val_loss:.4f}"
                    if epoch_info.get("lr"):
                        evt["lr"] = epoch_info["lr"]
                        msg += f", lr={epoch_info['lr']:.6f}"
                    if epoch_info.get("eta"):
                        evt["serverEta"] = epoch_info["eta"]
                        msg += f", ETA={epoch_info['eta']:.0f}s"
                    evt["message"] = msg
                    queue.put(evt)
                    continue

                # Check for tqdm batch progress within an epoch
                tqdm_info = _parse_tqdm_line(line)
                if tqdm_info:
                    batch_pct = tqdm_info["pct"]
                    batch_done = tqdm_info["done"]
                    batch_total = tqdm_info["total"]
                    # Overall progress = completed epochs + fraction of current epoch
                    epoch_fraction = batch_pct / 100.0
                    if total_epochs > 0:
                        overall_pct = min(99.0, ((current_epoch + epoch_fraction) / total_epochs) * 100.0)
                    else:
                        overall_pct = min(99.0, batch_pct)
                    evt = {
                        "phase": phase_name,
                        "done": round(overall_pct, 1),
                        "total": 100,
                        "epoch": current_epoch + 1,  # currently working on next epoch
                        "totalEpochs": total_epochs,
                        "batchDone": batch_done,
                        "batchTotal": batch_total,
                    }
                    if latest_train_loss is not None:
                        evt["trainLoss"] = latest_train_loss
                    if latest_val_loss is not None:
                        evt["valLoss"] = latest_val_loss
                    if batch_done is not None and batch_total is not None:
                        evt["message"] = f"Epoch {current_epoch + 1}/{total_epochs} — batch {batch_done}/{batch_total}"
                    else:
                        evt["message"] = f"Epoch {current_epoch + 1}/{total_epochs} — {batch_pct:.0f}%"
                    queue.put(evt)
                    continue

                # Check for info messages (frozen/unfrozen backbone, saved model, etc.)
                if "frozen" in line.lower() or "unfrozen" in line.lower() or "saved" in line.lower():
                    pct = min(99.0, (current_epoch / max(1, total_epochs)) * 100.0) if total_epochs > 0 else 0
                    queue.put({
                        "phase": phase_name,
                        "done": round(pct, 1),
                        "total": 100,
                        "epoch": current_epoch,
                        "totalEpochs": total_epochs,
                        "message": line.strip(),
                    })
                    continue
            else:
                # Non-training tasks: just parse tqdm percentage
                tqdm_info = _parse_tqdm_line(line)
                if tqdm_info:
                    evt = {
                        "phase": phase_name,
                        "done": round(tqdm_info["pct"], 1),
                        "total": 100,
                    }
                    if tqdm_info["done"] is not None and tqdm_info["total"] is not None:
                        evt["batchDone"] = tqdm_info["done"]
                        evt["batchTotal"] = tqdm_info["total"]
                        evt["message"] = f"{phase_name}: {tqdm_info['done']}/{tqdm_info['total']}"
                    queue.put(evt)

        return_code = proc.wait()
        _PROCESSES.pop(task_id, None)

        if return_code == 0:
            queue.put({"phase": "Complete", "done": 100, "total": 100, "message": "Complete"})
            result = {"status": "ok", "output": "\n".join(output_lines)}
        else:
            # Include last lines of output so the user can see the actual error
            tail = "\n".join(output_lines[-20:])
            err_msg = f"Process exited with code {return_code}"
            queue.put({
                "phase": "Error", "done": 0, "total": 100,
                "message": err_msg,
                "error": tail,
            })
            result = {"status": "error", "message": err_msg, "output": tail}

        _TASK_RESULTS[task_id] = result
        return result

    except Exception as exc:
        err_result = {"status": "error", "message": str(exc)}
        _TASK_RESULTS[task_id] = err_result
        queue.put({
            "phase": "Error", "done": 0, "total": 100,
            "message": str(exc), "error": str(exc),
        })
        return err_result
    finally:
        queue.put(None)  # Sentinel
        _PROCESSES.pop(task_id, None)

        def _cleanup():
            import time
            time.sleep(30)
            _PROGRESS_QUEUES.pop(task_id, None)
            _CANCEL_FLAGS.pop(task_id, None)
            _TASK_RESULTS.pop(task_id, None)
        threading.Thread(target=_cleanup, daemon=True).start()


# ─── Pydantic models ─────────────────────────────────────────────────────

class PrepareDataRequest(BaseModel):
    orthoPath: str
    shapefilePath: str
    outputDir: str = "data/train"
    tileSize: int = 512
    overlap: int = 64
    buffer: float = 2.0
    bufferMode: str = "fixed"  # "fixed", "attribute", or "field"
    bufferField: str = ""      # attribute column name when bufferMode="field"
    minRoadPixels: int = 10
    emptyFraction: float = 0.1
    workers: int = 4
    taskId: Optional[str] = None


class TrainRequest(BaseModel):
    imagesDir: str
    masksDir: str
    epochs: int = 0          # 0 = auto-detect
    batchSize: int = 0       # 0 = auto-detect from GPU/RAM
    lr: float = 0.0          # 0 = auto-detect
    numWorkers: int = -1     # -1 = auto
    model: str = "deeplabv3_resnet50"
    pretrainedBackbone: bool = True
    freezeBackboneEpochs: int = 3
    earlyStoppingPatience: int = 7
    initCheckpoint: Optional[str] = None
    outputCheckpoint: str = "checkpoints/road_unet.pt"
    taskId: Optional[str] = None


class PredictRequest(BaseModel):
    inputPath: str
    checkpointPath: str
    outputPath: str
    tileSize: int = 512
    overlap: int = 64
    numThreads: int = 4
    threshold: float = 0.5
    model: str = "auto"
    taskId: Optional[str] = None


class ListDirRequest(BaseModel):
    path: str
    extensions: Optional[List[str]] = None


class RasterInfoRequest(BaseModel):
    path: str


class RasterPreviewRequest(BaseModel):
    path: str
    maxSize: int = 512


# ─── App ──────────────────────────────────────────────────────────────────

app = FastAPI(title="Road Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Health & Info ────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/device-info")
def device_info():
    cuda_available = torch.cuda.is_available()
    gpu_name = ""
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "Unknown GPU"
    return {
        "cuda": cuda_available,
        "device": "cuda" if cuda_available else "cpu",
        "gpuName": gpu_name,
        "cpuCount": os.cpu_count() or 4,
    }


# ─── Offline base map ────────────────────────────────────────────────────

_BASE_MAP_CACHE: bytes | None = None


_NE_SHAPEFILE = Path(__file__).resolve().parent.parent / "data" / "ne_110m" / "ne_110m_admin_0_countries.shp"


def _render_base_map() -> bytes:
    """Render a low-res world map from the bundled Natural Earth shapefile."""
    global _BASE_MAP_CACHE
    if _BASE_MAP_CACHE is not None:
        return _BASE_MAP_CACHE

    world = None
    if _NE_SHAPEFILE.exists():
        try:
            import geopandas as gpd
            world = gpd.read_file(_NE_SHAPEFILE)
        except Exception:
            world = None

    W, H = 2048, 1024
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    if world is not None and len(world) > 0:
        for _, row in world.iterrows():
            geom = row.geometry
            if geom is None:
                continue
            polys = geom.geoms if hasattr(geom, "geoms") else [geom]
            for poly in polys:
                try:
                    coords = list(poly.exterior.coords)
                except Exception:
                    continue
                pixels = []
                for lon, lat in coords:
                    px = int((lon + 180) / 360 * W)
                    py = int((90 - lat) / 180 * H)
                    pixels.append((px, py))
                if len(pixels) >= 3:
                    draw.polygon(pixels, fill=(30, 41, 59), outline=(51, 65, 85))
    else:
        for lon in range(-180, 181, 30):
            px = int((lon + 180) / 360 * W)
            draw.line([(px, 0), (px, H)], fill=(30, 41, 59), width=1)
        for lat in range(-90, 91, 30):
            py = int((90 - lat) / 180 * H)
            draw.line([(0, py), (W, py)], fill=(30, 41, 59), width=1)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    _BASE_MAP_CACHE = buf.getvalue()
    return _BASE_MAP_CACHE


@app.get("/base-map")
def base_map():
    """Serve an offline low-res world map PNG rendered from Natural Earth data."""
    png_bytes = _render_base_map()
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


# ─── File operations ─────────────────────────────────────────────────────

@app.post("/list-dir")
def list_dir(req: ListDirRequest):
    target = Path(req.path)
    if not target.exists():
        return {"status": "error", "message": f"Path not found: {req.path}"}

    entries = []
    try:
        for item in sorted(target.iterdir()):
            if item.name.startswith(".") or item.name.startswith("$"):
                continue
            try:
                is_dir = item.is_dir()
            except (PermissionError, OSError):
                continue
            ext = item.suffix.lower() if not is_dir else ""
            if req.extensions and not is_dir:
                if ext not in req.extensions:
                    continue
            size = 0
            if not is_dir:
                try:
                    size = item.stat().st_size
                except (PermissionError, OSError):
                    size = 0
            entries.append({
                "name": item.name,
                "path": str(item),
                "isDir": is_dir,
                "ext": ext,
                "size": size,
            })
            if len(entries) >= 500:
                break
    except PermissionError:
        return {"status": "error", "message": f"Permission denied: {req.path}"}

    return {"status": "ok", "path": str(target), "entries": entries}


@app.post("/raster-info")
def raster_info(req: RasterInfoRequest):
    try:
        with rasterio.open(req.path) as src:
            bounds = src.bounds
            # Try to get WGS84 bounds
            wgs84_bounds = None
            try:
                from rasterio.warp import transform_bounds
                wgs84_bounds = transform_bounds(src.crs, "EPSG:4326", *bounds)
            except Exception:
                pass

            return {
                "status": "ok",
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "crs": str(src.crs) if src.crs else None,
                "bounds": {
                    "left": bounds.left,
                    "bottom": bounds.bottom,
                    "right": bounds.right,
                    "top": bounds.top,
                },
                "wgs84Bounds": {
                    "west": wgs84_bounds[0],
                    "south": wgs84_bounds[1],
                    "east": wgs84_bounds[2],
                    "north": wgs84_bounds[3],
                } if wgs84_bounds else None,
            }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.post("/raster-as-png")
def raster_as_png(req: RasterPreviewRequest):
    """Convert a raster to PNG for map preview. Returns image bytes."""
    try:
        with rasterio.open(req.path) as src:
            # Calculate downscale factor
            max_dim = max(src.width, src.height)
            scale = min(1.0, req.maxSize / max_dim) if max_dim > req.maxSize else 1.0
            out_w = max(1, int(src.width * scale))
            out_h = max(1, int(src.height * scale))

            # Read and downscale
            band_count = src.count
            if band_count >= 3:
                data = src.read([1, 2, 3], out_shape=(3, out_h, out_w))
            elif band_count == 1:
                band = src.read(1, out_shape=(out_h, out_w))
                data = np.stack([band, band, band])
            else:
                data = src.read(list(range(1, min(4, band_count + 1))), out_shape=(min(3, band_count), out_h, out_w))
                while data.shape[0] < 3:
                    data = np.concatenate([data, data[-1:]], axis=0)

            # Normalize to uint8
            rgb = np.transpose(data, (1, 2, 0)).astype(np.float64)
            lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if np.any(rgb > 0) else (0, 255)
            if hi <= lo:
                hi = lo + 1
            rgb = np.clip((rgb - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

            img = Image.fromarray(rgb)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)

            # Get WGS84 bounds for overlay
            wgs84_bounds = None
            try:
                from rasterio.warp import transform_bounds
                wgs84_bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            except Exception:
                pass

        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={
                "X-Bounds": (
                    f"{wgs84_bounds[0]},{wgs84_bounds[1]},{wgs84_bounds[2]},{wgs84_bounds[3]}"
                    if wgs84_bounds else ""
                ),
            },
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ─── Recommendations ─────────────────────────────────────────────────────

@app.post("/recommend-prepare")
def recommend_prepare(req: RasterInfoRequest):
    """Recommend prepare data parameters based on orthophoto size."""
    try:
        with rasterio.open(req.path) as src:
            width, height = src.width, src.height

        min_dim = min(width, height)
        if min_dim >= 4096:
            tile_size, overlap = 1024, 128
        elif min_dim >= 2048:
            tile_size, overlap = 768, 96
        elif min_dim >= 1024:
            tile_size, overlap = 512, 64
        else:
            tile_size, overlap = 256, 32

        return {
            "status": "ok",
            "width": width,
            "height": height,
            "tileSize": tile_size,
            "overlap": overlap,
            "buffer": 2.0,
            "minRoadPixels": 10,
            "emptyFraction": 0.2,
            "workers": max(1, min(8, (os.cpu_count() or 4) - 1)),
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def _estimate_auto_params(paired: int, model: str, has_cuda: bool) -> dict:
    """Replicate train.py auto-detection logic so the UI can show real values."""
    # ── Epochs (same logic as _estimate_epochs in train.py) ──
    if model.startswith("deeplabv3_resnet101"):
        if paired >= 500: epochs = 15
        elif paired >= 200: epochs = 20
        elif paired >= 100: epochs = 25
        else: epochs = 30
    elif model.startswith("deeplabv3"):
        if paired >= 500: epochs = 20
        elif paired >= 200: epochs = 25
        elif paired >= 100: epochs = 30
        else: epochs = 35
    else:  # unet
        if paired >= 500: epochs = 25
        elif paired >= 200: epochs = 30
        elif paired >= 100: epochs = 35
        else: epochs = 40

    # ── Batch size (same logic as _auto_batch_size in train.py) ──
    train_size = max(1, int(paired * 0.8))  # approximate after val split
    if has_cuda:
        try:
            free_vram = torch.cuda.mem_get_info()[0] / (1024 ** 3)
        except Exception:
            free_vram = 4.0
        if model == "deeplabv3_resnet101":
            bs = max(2, int(free_vram / 2.0))
        elif model == "deeplabv3_resnet50":
            bs = max(2, int(free_vram / 1.5))
        else:
            bs = max(1, int(free_vram / 0.8))
        bs = min(bs, 16, train_size)
    else:
        bs = min(4, train_size)

    if model.startswith("deeplabv3") and bs < 2:
        bs = 2

    # ── Learning rate (linear scaling rule, ref batch_size=4) ──
    base_lr = 0.0003 if model.startswith("deeplabv3") else 0.001
    lr = base_lr * (bs / 4.0)
    lr = max(1e-5, min(lr, 0.01))

    # ── Workers ──
    cpus = os.cpu_count() or 4
    workers = 0 if os.name == "nt" else max(1, min(int(cpus * 0.5), cpus - 2))

    return {"epochs": epochs, "batchSize": bs, "lr": round(lr, 6), "workers": workers}


@app.post("/recommend-train")
def recommend_train(body: dict):
    """Recommend training parameters based on dataset size and available hardware."""
    images_dir = Path(body.get("imagesDir", ""))
    masks_dir = Path(body.get("masksDir", ""))

    if not images_dir.exists() or not masks_dir.exists():
        return {"status": "error", "message": "Directories not found"}

    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    image_stems = {f.stem for f in images_dir.iterdir() if f.suffix.lower() in exts}
    mask_stems = {f.stem for f in masks_dir.iterdir() if f.suffix.lower() in exts}
    paired = len(image_stems & mask_stems)

    if paired == 0:
        return {"status": "error", "message": "No matching image/mask pairs found"}

    has_cuda = torch.cuda.is_available()

    # Pick model
    if paired < 40:
        model = "unet"
        pretrained = False
        freeze = 0
    elif paired < 200:
        model = "deeplabv3_resnet50"
        pretrained = True
        freeze = 3
    else:
        model = "deeplabv3_resnet101"
        pretrained = True
        freeze = 2

    auto = _estimate_auto_params(paired, model, has_cuda)

    return {
        "status": "ok",
        "paired": paired,
        "model": model,
        "pretrainedBackbone": pretrained,
        "freezeBackboneEpochs": freeze,
        # Auto-computed values (actual, not 0)
        "epochs": auto["epochs"],
        "batchSize": auto["batchSize"],
        "lr": auto["lr"],
        "numWorkers": auto["workers"],
    }


@app.post("/shapefile-fields")
def shapefile_fields(req: RasterInfoRequest):
    """Inspect a shapefile and return road-relevant fields + value distributions."""
    try:
        import geopandas as _gpd
        gdf = _gpd.read_file(req.path)

        result = {
            "status": "ok",
            "featureCount": len(gdf),
            "columns": [c for c in gdf.columns if c != "geometry"],
            "roadFields": {},
        }

        # Check for road-relevant fields
        for field_name in ("highway", "lanes", "width", "surface", "oneway", "maxspeed",
                           "carriagewa", "name", "ref"):
            if field_name in gdf.columns:
                non_null = gdf[field_name].dropna()
                non_null = non_null[non_null != ""]
                counts = non_null.value_counts().head(10)
                result["roadFields"][field_name] = {
                    "count": int(len(non_null)),
                    "total": len(gdf),
                    "topValues": {str(k): int(v) for k, v in counts.items()},
                }

        # Recommend buffer mode
        has_highway = "highway" in gdf.columns and gdf["highway"].dropna().count() > 0
        has_lanes = "lanes" in gdf.columns and gdf["lanes"].dropna().count() > 0
        has_width = "width" in gdf.columns and gdf["width"].dropna().count() > 0

        if has_highway or has_lanes or has_width:
            result["recommendedBufferMode"] = "attribute"
            result["bufferModeReason"] = (
                f"Found: {'highway' if has_highway else ''}"
                f"{', lanes' if has_lanes else ''}"
                f"{', width' if has_width else ''}"
                " — attribute-based buffering will produce more accurate masks"
            )
        else:
            result["recommendedBufferMode"] = "fixed"
            result["bufferModeReason"] = "No road attribute fields found, using fixed buffer"

        return result

    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.post("/recommend-predict")
def recommend_predict(req: RasterInfoRequest):
    """Recommend prediction parameters based on input image."""
    try:
        with rasterio.open(req.path) as src:
            width, height = src.width, src.height

        max_dim = max(width, height)
        if max_dim >= 8000:
            tile_size, overlap = 1024, 128
        elif max_dim >= 3000:
            tile_size, overlap = 768, 96
        else:
            tile_size, overlap = 512, 64

        return {
            "status": "ok",
            "width": width, "height": height,
            "tileSize": tile_size, "overlap": overlap,
            "numThreads": max(1, min(8, os.cpu_count() or 4)),
            "threshold": 0.5,
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


# ─── SSE progress endpoint ───────────────────────────────────────────────

@app.get("/progress/{task_id}")
async def progress_sse(task_id: str):
    """Stream real-time progress events for a running task via SSE."""

    async def _stream():
        import json as _json

        q: Optional[Queue] = None
        for _ in range(50):  # wait up to 5s for task to register
            q = _PROGRESS_QUEUES.get(task_id)
            if q is not None:
                break
            await asyncio.sleep(0.1)

        if q is None:
            yield 'event: error\ndata: {"message":"Task not found"}\n\n'
            return

        last_phase = ""
        last_error = ""

        while True:
            try:
                item = q.get(timeout=0.1)
            except Empty:
                await asyncio.sleep(0.05)
                continue

            if item is None:  # Sentinel — task finished
                if last_phase == "Error":
                    yield f'event: task-error\ndata: {_json.dumps({"message": last_error})}\n\n'
                else:
                    yield 'event: done\ndata: {}\n\n'
                return

            last_phase = item.get("phase", "")
            if last_phase == "Error":
                last_error = item.get("error") or item.get("message", "Unknown error")

            yield f"data: {_json.dumps(item)}\n\n"

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/cancel/{task_id}")
def cancel_task(task_id: str):
    """Cancel a running task."""
    _CANCEL_FLAGS[task_id] = True
    proc = _PROCESSES.get(task_id)
    if proc and proc.poll() is None:
        proc.terminate()
    return {"status": "ok", "message": f"Cancel signal sent for {task_id}"}


# ─── Core operations ─────────────────────────────────────────────────────

@app.post("/prepare-data")
def prepare_data(req: PrepareDataRequest):
    task_id = req.taskId or str(uuid.uuid4())

    command = [
        PYTHON_EXE,
        str(PROJECT_ROOT / "prepare_data.py"),
        "--ortho", req.orthoPath,
        "--shapefile", req.shapefilePath,
        "--output-dir", req.outputDir,
        "--tile-size", str(req.tileSize),
        "--overlap", str(req.overlap),
        "--buffer", str(req.buffer),
        "--min-road-pixels", str(req.minRoadPixels),
        "--include-empty", str(req.emptyFraction),
        "--workers", str(req.workers),
        "--buffer-mode", req.bufferMode,
    ]
    if req.bufferField:
        command.extend(["--buffer-field", req.bufferField])

    result = {"taskId": task_id}

    def _run():
        nonlocal result
        res = _run_subprocess(task_id, command, "Preparing tiles")
        result.update(res)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=0.5)  # Give it a moment to start

    return {"status": "ok", "taskId": task_id}


@app.post("/train")
def train(req: TrainRequest):
    task_id = req.taskId or str(uuid.uuid4())

    command = [
        PYTHON_EXE,
        str(PROJECT_ROOT / "train.py"),
        "--images-dir", req.imagesDir,
        "--masks-dir", req.masksDir,
        "--epochs", str(req.epochs),
        "--batch-size", str(req.batchSize),
        "--lr", str(req.lr),
        "--num-workers", str(req.numWorkers),
        "--model", req.model,
        "--freeze-backbone-epochs", str(req.freezeBackboneEpochs),
        "--early-stopping-patience", str(req.earlyStoppingPatience),
        "--output", req.outputCheckpoint,
    ]
    if req.initCheckpoint:
        command.extend(["--init-checkpoint", req.initCheckpoint])
    if req.pretrainedBackbone:
        command.append("--pretrained-backbone")

    def _run():
        res = _run_subprocess(task_id, command, "Training", total_epochs=req.epochs, is_training=True)
        _TASK_RESULTS[task_id] = res

    threading.Thread(target=_run, daemon=True).start()

    return {"status": "ok", "taskId": task_id}


@app.post("/predict")
def predict(req: PredictRequest):
    task_id = req.taskId or str(uuid.uuid4())

    command = [
        PYTHON_EXE,
        str(PROJECT_ROOT / "predict.py"),
        "--input", req.inputPath,
        "--checkpoint", req.checkpointPath,
        "--output", req.outputPath,
        "--tile-size", str(req.tileSize),
        "--overlap", str(req.overlap),
        "--num-threads", str(req.numThreads),
        "--threshold", str(req.threshold),
        "--model", req.model,
    ]

    def _run():
        res = _run_subprocess(task_id, command, "Predicting")
        _TASK_RESULTS[task_id] = res

    threading.Thread(target=_run, daemon=True).start()

    return {"status": "ok", "taskId": task_id}


# ─── Task result retrieval ────────────────────────────────────────────────

_TASK_RESULTS: Dict[str, dict] = {}


@app.get("/task-result/{task_id}")
def task_result(task_id: str):
    """Get the result of a completed task."""
    result = _TASK_RESULTS.get(task_id)
    if result:
        return result
    return {"status": "pending", "message": "Task still running or not found"}
