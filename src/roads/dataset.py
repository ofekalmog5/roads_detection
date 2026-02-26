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


class RoadSegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        image_suffix: str = "auto",
        mask_suffix: str = "auto",
        transform: Callable | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_suffix = image_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform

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

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        if path.suffix.lower() in {".tif", ".tiff"}:
            with rasterio.open(path) as src:
                image = src.read([1, 2, 3])
            return np.transpose(image, (1, 2, 0))

        image = np.array(Image.open(path).convert("RGB"))
        return image

    @staticmethod
    def _read_mask(path: Path) -> np.ndarray:
        if path.suffix.lower() in {".tif", ".tiff"}:
            with rasterio.open(path) as src:
                mask = src.read(1)
            return mask

        mask = np.array(Image.open(path).convert("L"))
        return mask

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_files[idx]
        mask_path = self.mask_by_stem[image_path.stem]

        image = self._read_image(image_path)
        mask = self._read_mask(mask_path)

        image = _normalize_rgb(image)
        mask = (mask > 0).astype(np.float32)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()
            mask = torch.from_numpy(mask).float().unsqueeze(0)

        return image, mask
