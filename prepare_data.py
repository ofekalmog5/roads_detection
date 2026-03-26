"""
Prepare training data from Shapefile + Orthophoto.

Given:
  - A large orthophoto (RGB GeoTIFF)
  - A shapefile with road vectors (lines/polygons)

Produces:
  - Tiled image patches (e.g. 512x512)
  - Matching binary mask tiles (road=255, background=0)

Usage:
    python prepare_data.py \
        --ortho path/to/orthophoto.tif \
        --shapefile path/to/roads.shp \
        --output-dir data/train \
        --tile-size 512 \
        --overlap 64 \
        --buffer 2.0

    # Use attribute-based buffering (per-feature width from highway/lanes/width):
    python prepare_data.py \
        --ortho path/to/orthophoto.tif \
        --shapefile path/to/roads.shp \
        --buffer-mode attribute
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.windows import Window
from tqdm import tqdm


# ── Highway type → default road half-width in meters ──────────────────────
# These are typical single-direction half-widths. The buffer is applied to
# each side of the centerline, so the total road footprint = 2 × half-width.

HIGHWAY_HALF_WIDTH: dict[str, float] = {
    # Major roads
    "motorway":        7.0,
    "motorway_link":   4.5,
    "trunk":           6.0,
    "trunk_link":      4.0,
    "primary":         5.0,
    "primary_link":    3.5,
    "secondary":       4.0,
    "secondary_link":  3.0,
    "tertiary":        3.5,
    "tertiary_link":   2.5,
    # Minor roads
    "residential":     2.5,
    "unclassified":    2.5,
    "living_street":   2.0,
    "service":         2.0,
    # Pedestrian / non-vehicle
    "pedestrian":      1.5,
    "footway":         1.0,
    "cycleway":        1.0,
    "path":            0.8,
    "track":           1.5,
    "steps":           0.8,
    "bridleway":       1.0,
    # Fallback
    "road":            3.0,
    "construction":    3.0,
}

DEFAULT_LANE_WIDTH = 3.25  # meters per lane (standard)


def compute_per_feature_buffer(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Compute a per-feature buffer distance (in meters) based on attribute fields.

    Priority:
      1. 'width' field   → use width / 2 directly
      2. 'lanes' field   → lanes × 3.25m / 2
      3. 'highway' field → lookup from HIGHWAY_HALF_WIDTH table
      4. Fallback        → 2.0 m
    """
    has_width = "width" in gdf.columns
    has_lanes = "lanes" in gdf.columns
    has_highway = "highway" in gdf.columns

    buffers = []
    for _, row in gdf.iterrows():
        buf = None

        # 1) Explicit width attribute (full road width → half for buffer)
        if has_width and row.get("width") not in (None, "", "nan"):
            try:
                buf = float(str(row["width"]).replace("m", "").strip()) / 2.0
            except (ValueError, TypeError):
                buf = None

        # 2) Lanes × lane width
        if buf is None and has_lanes and row.get("lanes") not in (None, "", "nan"):
            try:
                n_lanes = float(str(row["lanes"]).strip())
                buf = (n_lanes * DEFAULT_LANE_WIDTH) / 2.0
            except (ValueError, TypeError):
                buf = None

        # 3) Highway type lookup
        if buf is None and has_highway and row.get("highway") not in (None, "", "nan"):
            hw = str(row["highway"]).strip().lower()
            buf = HIGHWAY_HALF_WIDTH.get(hw)

        # 4) Fallback
        if buf is None:
            buf = 2.0

        buffers.append(max(0.5, buf))  # Minimum 0.5m so features are visible

    gdf = gdf.copy()
    gdf["_buffer_m"] = buffers
    return gdf


def compute_buffer_from_field(
    gdf: gpd.GeoDataFrame,
    field_name: str,
    fallback: float = 2.0,
) -> gpd.GeoDataFrame:
    """
    Read buffer distance directly from a user-specified attribute field.

    The field value is treated as the *full road width* in meters → half for buffer.
    If the field contains a highway-type string, it is looked up in HIGHWAY_HALF_WIDTH.
    If the value is null/empty/unparseable, fallback (default 2.0m) is used.
    """
    if field_name not in gdf.columns:
        print(f"  Warning: field '{field_name}' not found in shapefile. "
              f"Available: {[c for c in gdf.columns if c != 'geometry']}")
        print(f"  Using fallback buffer = {fallback}m for all features")
        gdf = gdf.copy()
        gdf["_buffer_m"] = fallback
        return gdf

    buffers = []
    used_fallback = 0
    for _, row in gdf.iterrows():
        raw = row.get(field_name)
        buf = None

        if raw is not None and str(raw).strip() not in ("", "nan", "None"):
            val_str = str(raw).strip()

            # Try numeric → treat as full road width in meters → half for buffer
            try:
                numeric_val = float(val_str.replace("m", "").replace("M", "").strip())
                if numeric_val > 0:
                    buf = numeric_val / 2.0
            except (ValueError, TypeError):
                pass

            # If not numeric, try as highway-type string → lookup table
            if buf is None:
                hw = val_str.lower()
                half_w = HIGHWAY_HALF_WIDTH.get(hw)
                if half_w is not None:
                    buf = half_w

        if buf is None:
            buf = fallback
            used_fallback += 1

        buffers.append(max(0.5, buf))

    gdf = gdf.copy()
    gdf["_buffer_m"] = buffers

    total = len(gdf)
    resolved = total - used_fallback
    print(f"  Field '{field_name}': {resolved}/{total} features resolved, "
          f"{used_fallback} used fallback ({fallback}m)")

    return gdf


def buffer_geometries(gdf: gpd.GeoDataFrame, buffer_meters: float) -> gpd.GeoDataFrame:
    """Apply a uniform buffer to all road centerlines."""
    if buffer_meters <= 0:
        return gdf

    if gdf.crs and gdf.crs.is_geographic:
        centroid = gdf.geometry.unary_union.centroid
        utm_zone = int((centroid.x + 180) / 6) + 1
        hemisphere = "north" if centroid.y >= 0 else "south"
        utm_crs = f"+proj=utm +zone={utm_zone} +{hemisphere} +datum=WGS84"

        gdf_proj = gdf.to_crs(utm_crs)
        gdf_proj["geometry"] = gdf_proj.geometry.buffer(buffer_meters)
        gdf = gdf_proj.to_crs(gdf.crs)
    else:
        gdf["geometry"] = gdf.geometry.buffer(buffer_meters)

    return gdf


def buffer_geometries_per_feature(
    gdf: gpd.GeoDataFrame,
    field_name: str | None = None,
    fallback: float = 2.0,
) -> gpd.GeoDataFrame:
    """Apply per-feature buffer based on attribute table fields.

    If field_name is given, values are read directly from that column.
    Otherwise, uses the automatic priority chain (width > lanes > highway > fallback).
    """
    if field_name:
        gdf = compute_buffer_from_field(gdf, field_name, fallback=fallback)
    else:
        gdf = compute_per_feature_buffer(gdf)

    original_crs = gdf.crs
    if gdf.crs and gdf.crs.is_geographic:
        centroid = gdf.geometry.unary_union.centroid
        utm_zone = int((centroid.x + 180) / 6) + 1
        hemisphere = "north" if centroid.y >= 0 else "south"
        utm_crs = f"+proj=utm +zone={utm_zone} +{hemisphere} +datum=WGS84"
        gdf = gdf.to_crs(utm_crs)

    gdf["geometry"] = [
        geom.buffer(buf) if geom is not None and not geom.is_empty else geom
        for geom, buf in zip(gdf.geometry, gdf["_buffer_m"])
    ]

    if original_crs and original_crs.is_geographic:
        gdf = gdf.to_crs(original_crs)

    # Print summary
    buf_col = gdf["_buffer_m"]
    print(f"  Per-feature buffer stats: min={buf_col.min():.1f}m, "
          f"max={buf_col.max():.1f}m, mean={buf_col.mean():.1f}m")

    return gdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare training data from Shapefile + Orthophoto"
    )
    parser.add_argument(
        "--ortho", type=Path, required=True,
        help="Input RGB orthophoto (GeoTIFF)",
    )
    parser.add_argument(
        "--shapefile", type=Path, required=True,
        help="Shapefile (.shp) with road vectors (lines or polygons)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/train"),
        help="Output directory (will create images/ and masks/ inside)",
    )
    parser.add_argument(
        "--tile-size", type=int, default=512,
        help="Tile size in pixels (default: 512)",
    )
    parser.add_argument(
        "--overlap", type=int, default=64,
        help="Overlap between tiles in pixels (default: 64)",
    )
    parser.add_argument(
        "--buffer", type=float, default=2.0,
        help="Uniform buffer around road lines in meters (default: 2.0). "
             "Ignored when --buffer-mode=attribute.",
    )
    parser.add_argument(
        "--buffer-mode", type=str, default="fixed",
        choices=["fixed", "attribute", "field"],
        help="'fixed' = uniform buffer (--buffer value). "
             "'attribute' = auto per-feature (highway/lanes/width). "
             "'field' = read buffer from a specific attribute column (--buffer-field).",
    )
    parser.add_argument(
        "--buffer-field", type=str, default="",
        help="When --buffer-mode=field, the attribute column name to read "
             "road width from (e.g. 'width', 'lanes', 'highway'). "
             "Numeric values = full road width in meters; string values = "
             "looked up in the highway-type table.",
    )
    parser.add_argument(
        "--min-road-pixels", type=int, default=10,
        help="Skip tiles with fewer road pixels than this (default: 10). "
             "Set to 0 to keep all tiles.",
    )
    parser.add_argument(
        "--include-empty", type=float, default=0.1,
        help="Fraction of empty (no-road) tiles to keep for negative samples (default: 0.1). "
             "Set to 0 to skip all empty tiles, 1.0 to keep all.",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)),
        help="Number of worker threads for tile creation (default: CPU-based).",
    )
    return parser.parse_args()


def should_keep_empty_tile(idx: int, include_empty_fraction: float) -> bool:
    if include_empty_fraction <= 0:
        return False
    if include_empty_fraction >= 1:
        return True
    value = ((idx * 1103515245 + 12345) & 0x7FFFFFFF) / 0x7FFFFFFF
    return value < include_empty_fraction


def load_and_reproject_shapefile(
    shp_path: Path, target_crs: str | dict
) -> gpd.GeoDataFrame:
    """Load shapefile and reproject to match the orthophoto CRS."""
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        print(f"Warning: Shapefile has no CRS, assuming same as raster")
        gdf = gdf.set_crs(target_crs)
    elif str(gdf.crs) != str(target_crs):
        print(f"Reprojecting shapefile from {gdf.crs} to {target_crs}")
        gdf = gdf.to_crs(target_crs)
    return gdf


def rasterize_roads_for_window(
    gdf: gpd.GeoDataFrame,
    transform: rasterio.Affine,
    width: int,
    height: int,
    burn_value: int = 255,
) -> np.ndarray:
    """Rasterize road geometries within a specific window."""
    left = transform.c
    top = transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e

    from shapely.geometry import box
    window_box = box(min(left, right), min(top, bottom), max(left, right), max(top, bottom))

    intersecting = gdf[gdf.geometry.intersects(window_box)]

    if intersecting.empty:
        return np.zeros((height, width), dtype=np.uint8)

    shapes = [(geom, burn_value) for geom in intersecting.geometry if geom is not None and not geom.is_empty]

    if not shapes:
        return np.zeros((height, width), dtype=np.uint8)

    mask = features.rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    return mask


def generate_tile_windows(
    raster_height: int,
    raster_width: int,
    tile_size: int,
    overlap: int,
) -> list[tuple[int, int, int, int]]:
    """Generate (row_off, col_off, height, width) tuples for tiling."""
    stride = max(1, tile_size - overlap)
    tiles = []

    for row_off in range(0, raster_height, stride):
        for col_off in range(0, raster_width, stride):
            h = min(tile_size, raster_height - row_off)
            w = min(tile_size, raster_width - col_off)

            if h < tile_size // 2 or w < tile_size // 2:
                continue

            tiles.append((row_off, col_off, h, w))

    return tiles


def prepare_training_data(
    ortho_path: Path,
    shp_path: Path,
    output_dir: Path,
    tile_size: int = 512,
    overlap: int = 64,
    buffer_meters: float = 2.0,
    buffer_mode: str = "fixed",
    buffer_field: str = "",
    min_road_pixels: int = 10,
    include_empty_fraction: float = 0.1,
    workers: int = 4,
) -> dict[str, int]:
    """
    Main function: tile orthophoto + rasterize shapefile into training data.

    Returns dict with statistics about the created dataset.
    """
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    for old_file in images_dir.glob("*.tif"):
        old_file.unlink()
    for old_file in masks_dir.glob("*.tif"):
        old_file.unlink()

    with rasterio.open(ortho_path) as src:
        crs = src.crs
        full_transform = src.transform
        raster_height = src.height
        raster_width = src.width
        band_count = src.count
        profile = src.profile.copy()

    print(f"Orthophoto: {raster_width}x{raster_height} pixels, {band_count} bands, CRS: {crs}")

    print(f"Loading shapefile: {shp_path}")
    gdf = load_and_reproject_shapefile(shp_path, crs)
    print(f"  {len(gdf)} features loaded")

    # Buffer road lines
    if buffer_mode == "field" and buffer_field:
        print(f"  Buffering by user-specified field: '{buffer_field}' (fallback={buffer_meters}m)")
        gdf = buffer_geometries_per_feature(gdf, field_name=buffer_field, fallback=buffer_meters)
    elif buffer_mode == "attribute":
        print("  Buffering by attribute table (highway / lanes / width)")
        gdf = buffer_geometries_per_feature(gdf, fallback=buffer_meters)
    elif buffer_meters > 0:
        print(f"  Buffering road lines by {buffer_meters}m (uniform)")
        gdf = buffer_geometries(gdf, buffer_meters)

    tile_windows = generate_tile_windows(raster_height, raster_width, tile_size, overlap)
    print(f"Generated {len(tile_windows)} tile positions ({tile_size}x{tile_size}, overlap={overlap})")

    stats = {"total_tiles": len(tile_windows), "saved_with_roads": 0, "saved_empty": 0, "skipped": 0}

    tasks = [(idx, row_off, col_off, h, w) for idx, (row_off, col_off, h, w) in enumerate(tile_windows)]
    rgb_bands = min(3, band_count)

    def process_one_tile(task: tuple[int, int, int, int, int]) -> str:
        idx, row_off, col_off, h, w = task
        with rasterio.open(ortho_path) as src:
            window = Window(col_off, row_off, w, h)
            tile_transform = src.window_transform(window)
            image_tile = src.read(list(range(1, rgb_bands + 1)), window=window)

        mask_tile = rasterize_roads_for_window(gdf, tile_transform, w, h)
        road_pixel_count = int(np.sum(mask_tile > 0))

        if road_pixel_count < min_road_pixels:
            if not should_keep_empty_tile(idx, include_empty_fraction):
                return "skipped"
            status = "saved_empty"
        else:
            status = "saved_with_roads"

        if h < tile_size or w < tile_size:
            padded_image = np.zeros((rgb_bands, tile_size, tile_size), dtype=image_tile.dtype)
            padded_image[:, :h, :w] = image_tile
            image_tile = padded_image

            padded_mask = np.zeros((tile_size, tile_size), dtype=mask_tile.dtype)
            padded_mask[:h, :w] = mask_tile
            mask_tile = padded_mask

        tile_name = f"tile_{idx:05d}.tif"

        img_profile = profile.copy()
        img_profile.update(
            width=tile_size,
            height=tile_size,
            count=rgb_bands,
            transform=tile_transform,
            compress="lzw",
        )
        with rasterio.open(images_dir / tile_name, "w", **img_profile) as dst:
            dst.write(image_tile)

        mask_profile = profile.copy()
        mask_profile.update(
            width=tile_size,
            height=tile_size,
            count=1,
            dtype=rasterio.uint8,
            transform=tile_transform,
            compress="lzw",
        )
        with rasterio.open(masks_dir / tile_name, "w", **mask_profile) as dst:
            dst.write(mask_tile, 1)

        return status

    workers = max(1, int(workers))
    print(f"Creating tiles with {workers} worker thread(s)")
    if workers == 1:
        for task in tqdm(tasks, desc="Creating tiles"):
            result = process_one_tile(task)
            stats[result] += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_one_tile, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Creating tiles"):
                result = future.result()
                stats[result] += 1

    saved_total = stats["saved_with_roads"] + stats["saved_empty"]
    print(f"\n{'='*50}")
    print(f"Dataset created in: {output_dir}")
    print(f"  Images: {images_dir}")
    print(f"  Masks:  {masks_dir}")
    print(f"  Total tiles generated: {stats['total_tiles']}")
    print(f"  Saved with roads: {stats['saved_with_roads']}")
    print(f"  Saved empty (negative samples): {stats['saved_empty']}")
    print(f"  Skipped (empty): {stats['skipped']}")
    print(f"  Final dataset size: {saved_total} tiles")

    if saved_total < 8:
        print("\nWarning: very small dataset after tiling.")
        print("  This often happens with large tile size (e.g. 1024) on a small AOI.")
        print("  Recommended:")
        print("   - Reduce --tile-size to 512 (or 768)")
        print("   - Increase --overlap (e.g. 128-256)")
        print("   - Increase --include-empty to keep more negative samples")
        print("   - For tiny datasets use model=unet (DeepLabV3 is less stable)")
    elif saved_total < 20:
        print("\nNote: dataset is small. Training may overfit.")
        print("  Consider smaller tiles or more AOI coverage.")

    print(f"{'='*50}")

    return stats


def main() -> None:
    args = parse_args()

    if not args.ortho.exists():
        print(f"Error: Orthophoto not found: {args.ortho}")
        return
    if not args.shapefile.exists():
        print(f"Error: Shapefile not found: {args.shapefile}")
        return

    prepare_training_data(
        ortho_path=args.ortho,
        shp_path=args.shapefile,
        output_dir=args.output_dir,
        tile_size=args.tile_size,
        overlap=args.overlap,
        buffer_meters=args.buffer,
        buffer_mode=args.buffer_mode,
        buffer_field=args.buffer_field,
        min_road_pixels=args.min_road_pixels,
        include_empty_fraction=args.include_empty,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
