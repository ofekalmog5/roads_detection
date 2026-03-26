"""
SpaceNet Roads Dataset Loader
Convert SpaceNet GeoJSON road vectors to binary raster masks for training.

SpaceNet provides:
- 400x400m tiles in 8-band or 3-band GeoTIFF format
- GeoJSON road vectors with road type and speed attributes

This module converts the vector labels to binary masks matching the image tiles.
"""

from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from shapely.geometry import shape
from tqdm import tqdm


def geojson_to_mask(
    geojson_path: Path,
    reference_tif: Path,
    output_mask_path: Path,
    burn_value: int = 255,
    buffer_meters: float = 2.0,
) -> None:
    """
    Rasterize a GeoJSON road file to a binary mask matching a reference GeoTIFF.

    Args:
        geojson_path: Path to SpaceNet GeoJSON file with road LineStrings
        reference_tif: Path to the corresponding image GeoTIFF (for georef + shape)
        output_mask_path: Where to save the output binary mask GeoTIFF
        burn_value: Pixel value for roads (default 255 for binary)
        buffer_meters: Buffer width around road centerlines in meters (default 2m = ~1 pixel each side at 30cm res)
    """
    with rasterio.open(reference_tif) as src:
        meta = src.meta.copy()
        transform = src.transform
        out_shape = (src.height, src.width)
        crs = src.crs

    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(crs)

    # Buffer road centerlines to create width
    gdf["geometry"] = gdf.geometry.buffer(buffer_meters)

    # Rasterize
    shapes = [(geom, burn_value) for geom in gdf.geometry if geom is not None]
    
    if not shapes:
        # No roads in this tile - create empty mask
        mask = np.zeros(out_shape, dtype=np.uint8)
    else:
        mask = features.rasterize(
            shapes=shapes,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype=np.uint8,
        )

    # Write mask
    meta.update(dtype=rasterio.uint8, count=1, compress="lzw")
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    
    with rasterio.open(output_mask_path, "w", **meta) as dst:
        dst.write(mask, 1)


def process_spacenet_aoi(
    images_dir: Path,
    geojson_dir: Path,
    output_masks_dir: Path,
    image_pattern: str = "*.tif",
    buffer_meters: float = 2.0,
) -> None:
    """
    Process an entire SpaceNet AOI: convert all GeoJSON files to masks.

    SpaceNet structure example:
        AOI_2_Vegas/
            RGB-PanSharpen/
                RGB-PanSharpen_AOI_2_Vegas_img1.tif
                RGB-PanSharpen_AOI_2_Vegas_img2.tif
            geojson_roads/
                RGB-PanSharpen_AOI_2_Vegas_img1.geojson
                RGB-PanSharpen_AOI_2_Vegas_img2.geojson

    Args:
        images_dir: Directory containing RGB/MS GeoTIFF tiles
        geojson_dir: Directory containing road GeoJSON files
        output_masks_dir: Where to write binary masks
        image_pattern: Glob pattern for images (default: *.tif)
        buffer_meters: Road width buffer in meters
    """
    images_dir = Path(images_dir)
    geojson_dir = Path(geojson_dir)
    output_masks_dir = Path(output_masks_dir)
    output_masks_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(images_dir.glob(image_pattern))
    if not image_files:
        raise ValueError(f"No images found in {images_dir} with pattern {image_pattern}")

    print(f"Processing {len(image_files)} tiles from {images_dir.name}")
    
    # Build a map of image numbers to geojson files for flexible matching
    geojson_map = {}
    for gj in geojson_dir.rglob("*.geojson"):
        # Extract img number (e.g., "img1454" from spacenetroads_AOI_2_Vegas_img1454.geojson)
        import re
        match = re.search(r'img(\d+)', gj.stem)
        if match:
            geojson_map[match.group(0)] = gj  # Store as "img1454" -> path
    
    for img_path in tqdm(image_files, desc="Converting GeoJSON→Masks"):
        # Extract image number from filename (e.g., "img1454" from RGB-PanSharpen_AOI_2_Vegas_img1454.tif)
        import re
        match = re.search(r'img(\d+)', img_path.stem)
        
        if not match or match.group(0) not in geojson_map:
            print(f"Warning: No GeoJSON for {img_path.name}, creating empty mask")
            # Create empty mask
            with rasterio.open(img_path) as src:
                meta = src.meta.copy()
                meta.update(dtype=rasterio.uint8, count=1, compress="lzw")
                mask = np.zeros((src.height, src.width), dtype=np.uint8)
            
            output_path = output_masks_dir / img_path.name
            with rasterio.open(output_path, "w", **meta) as dst:
                dst.write(mask, 1)
            continue

        geojson_path = geojson_map[match.group(0)]
        output_path = output_masks_dir / img_path.name
        geojson_to_mask(geojson_path, img_path, output_path, burn_value=255, buffer_meters=buffer_meters)

    print(f"✓ Created {len(image_files)} masks in {output_masks_dir}")


def extract_rgb_from_8band(
    input_8band_dir: Path,
    output_rgb_dir: Path,
    rgb_bands: tuple[int, int, int] = (5, 3, 2),
) -> None:
    """
    Extract RGB bands from SpaceNet 8-band imagery (if needed).

    SpaceNet sometimes provides 8-band multispectral images.
    For RGB training, extract [R, G, B] bands.

    Args:
        input_8band_dir: Directory with 8-band GeoTIFF files
        output_rgb_dir: Where to save 3-band RGB GeoTIFFs
        rgb_bands: Band indices for [R, G, B] (1-indexed, default: 5,3,2 for SpaceNet)
    """
    input_8band_dir = Path(input_8band_dir)
    output_rgb_dir = Path(output_rgb_dir)
    output_rgb_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(input_8band_dir.glob("*.tif"))
    print(f"Extracting RGB from {len(image_files)} 8-band images")

    for img_path in tqdm(image_files, desc="Extracting RGB bands"):
        with rasterio.open(img_path) as src:
            if src.count < max(rgb_bands):
                print(f"Warning: {img_path.name} has only {src.count} bands, skipping")
                continue

            rgb = src.read(rgb_bands)  # Read R, G, B
            meta = src.meta.copy()
            meta.update(count=3, compress="lzw")

        output_path = output_rgb_dir / img_path.name
        with rasterio.open(output_path, "w", **meta) as dst:
            dst.write(rgb)

    print(f"✓ Created {len(image_files)} RGB images in {output_rgb_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("Usage: python spacenet_loader.py <images_dir> <geojson_dir> <output_masks_dir> [buffer_meters]")
        print("\nExample:")
        print("  python spacenet_loader.py data/spacenet/AOI_2_Vegas/RGB-PanSharpen \\")
        print("                            data/spacenet/AOI_2_Vegas/geojson_roads \\")
        print("                            data/spacenet/AOI_2_Vegas/masks \\")
        print("                            2.5")
        sys.exit(1)

    images_dir = Path(sys.argv[1])
    geojson_dir = Path(sys.argv[2])
    output_masks_dir = Path(sys.argv[3])
    buffer_meters = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0

    process_spacenet_aoi(images_dir, geojson_dir, output_masks_dir, buffer_meters=buffer_meters)
