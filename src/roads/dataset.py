from __future__ import annotations

from pathlib import Path
from collections import Counter
from typing import Callable

import numpy as np
from PIL import Image
import rasterio
import torch
from torch.utils.data import Dataset


def _normalize_rgb(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    max_val = image.max() if image.max() > 0 else 1.0
    image = image / max_val
    return np.clip(image, 0.0, 1.0)


def _read_image(path: Path) -> np.ndarray:
    """Read an RGB image as HWC uint8/uint16 numpy array."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            image = src.read([1, 2, 3])
        return np.transpose(image, (1, 2, 0))
    return np.array(Image.open(path).convert("RGB"))


def _read_mask(path: Path) -> np.ndarray:
    """Read a single-band mask as HW numpy array."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            return src.read(1)
    return np.array(Image.open(path).convert("L"))


# ── Data augmentation (geometric + color, applied jointly to image+mask) ──

def _augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Fast in-place augmentation using only numpy (no extra dependencies).
    Image is HWC float32 [0,1].  Mask is HW float32 {0,1}.
    """
    # Random horizontal flip (50%)
    if np.random.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    # Random vertical flip (50%)
    if np.random.random() < 0.5:
        image = np.ascontiguousarray(image[::-1])
        mask = np.ascontiguousarray(mask[::-1])

    # Random 90-degree rotation (25% each: 0, 90, 180, 270)
    k = np.random.randint(0, 4)
    if k > 0:
        image = np.rot90(image, k, axes=(0, 1)).copy()
        mask = np.rot90(mask, k, axes=(0, 1)).copy()

    # Random brightness/contrast jitter (image only, small range)
    if np.random.random() < 0.5:
        # Brightness shift: +/- 0.08
        delta = np.random.uniform(-0.08, 0.08)
        image = np.clip(image + delta, 0.0, 1.0)

    if np.random.random() < 0.3:
        # Contrast: scale around mean
        factor = np.random.uniform(0.85, 1.15)
        mean = image.mean()
        image = np.clip((image - mean) * factor + mean, 0.0, 1.0)

    return image, mask


class RoadSegmentationDataset(Dataset):
    """
    Road segmentation dataset with optional in-memory caching and augmentation.

    Parameters
    ----------
    cache_in_memory : bool
        If True, all tiles are loaded into RAM on init (fast epochs, uses more RAM).
        Recommended when dataset fits in memory (< ~4 GB).
    augment : bool
        If True, apply random geometric + color augmentations during training.
    """

    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        image_suffix: str = "auto",
        mask_suffix: str = "auto",
        transform: Callable | None = None,
        cache_in_memory: bool = False,
        augment: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_suffix = image_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.augment = augment

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")

        self.supported_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

        self.image_files = self._collect_files(self.images_dir, self.image_suffix)
        mask_files = self._collect_files(self.masks_dir, self.mask_suffix)
        self.mask_by_stem = {path.stem: path for path in mask_files}

        if not self.image_files:
            raise ValueError(
                f"No image files found in {self.images_dir}. "
                f"Use supported extensions: {sorted(self.supported_exts)}"
            )

        missing_masks = [img.name for img in self.image_files if img.stem not in self.mask_by_stem]
        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise FileNotFoundError(
                f"Missing masks for {len(missing_masks)} image(s). "
                f"First missing: {preview}. "
                f"Image and mask filenames must share the same stem."
            )

        self.image_files = self._filter_to_dominant_size(self.image_files)

        if not self.image_files:
            raise ValueError(
                "No valid image/mask pairs remained after size filtering. "
                "Ensure images and masks share one consistent resolution."
            )

        # ── In-memory cache ──
        self._cache_images: list[np.ndarray] | None = None
        self._cache_masks: list[np.ndarray] | None = None
        if cache_in_memory:
            self._preload_cache()

    def _preload_cache(self) -> None:
        """Load all images and masks into RAM as pre-normalized numpy arrays."""
        n = len(self.image_files)
        # Estimate memory: 512x512x3 float32 = ~3MB per tile
        sample = _read_image(self.image_files[0])
        tile_bytes = sample.nbytes * 4  # float32
        mask_bytes = sample.shape[0] * sample.shape[1] * 4
        total_mb = n * (tile_bytes + mask_bytes) / (1024 ** 2)
        print(f"Caching {n} tiles in memory (~{total_mb:.0f} MB)...", end=" ", flush=True)

        self._cache_images = []
        self._cache_masks = []
        for img_path in self.image_files:
            mask_path = self.mask_by_stem[img_path.stem]
            img = _normalize_rgb(_read_image(img_path))  # HWC float32 [0,1]
            msk = (_read_mask(mask_path) > 0).astype(np.float32)  # HW float32
            self._cache_images.append(img)
            self._cache_masks.append(msk)
        print("done.")

    def _collect_files(self, folder: Path, suffix: str) -> list[Path]:
        if suffix != "auto":
            files = sorted(folder.glob(f"*{suffix}"))
            return [f for f in files if f.suffix.lower() in self.supported_exts]

        files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in self.supported_exts]
        return sorted(files)

    @staticmethod
    def _read_shape(path: Path) -> tuple[int, int]:
        if path.suffix.lower() in {".tif", ".tiff"}:
            with rasterio.open(path) as src:
                return src.height, src.width
        with Image.open(path) as img:
            width, height = img.size
        return height, width

    def _filter_to_dominant_size(self, image_files: list[Path]) -> list[Path]:
        pair_shapes: list[tuple[Path, tuple[int, int], tuple[int, int]]] = []
        for img_path in image_files:
            mask_path = self.mask_by_stem[img_path.stem]
            img_shape = self._read_shape(img_path)
            mask_shape = self._read_shape(mask_path)
            if img_shape != mask_shape:
                continue
            pair_shapes.append((img_path, img_shape, mask_shape))

        if not pair_shapes:
            return []

        shape_counter = Counter(shape for _, shape, _ in pair_shapes)
        dominant_shape, _ = shape_counter.most_common(1)[0]
        filtered = [img_path for img_path, img_shape, _ in pair_shapes if img_shape == dominant_shape]

        dropped = len(image_files) - len(filtered)
        if dropped > 0:
            print(
                f"Warning: dropped {dropped} image/mask pair(s) with mixed sizes. "
                f"Using dominant size: {dominant_shape[0]}x{dominant_shape[1]}"
            )

        return filtered

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # ── Load (from cache or disk) ──
        if self._cache_images is not None:
            image = self._cache_images[idx].copy()  # copy so augmentation doesn't mutate cache
            mask = self._cache_masks[idx].copy()
        else:
            image_path = self.image_files[idx]
            mask_path = self.mask_by_stem[image_path.stem]
            image = _normalize_rgb(_read_image(image_path))  # HWC float32
            mask = (_read_mask(mask_path) > 0).astype(np.float32)  # HW float32

        # ── Augmentation ──
        if self.augment:
            image, mask = _augment(image, mask)

        # ── Transform or default tensor conversion ──
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1)).copy()).float()
            mask = torch.from_numpy(mask.copy()).float().unsqueeze(0)

        return image, mask
