"""
GCP Dataset Module
Handles loading, augmentation, and preprocessing of aerial GCP images.
"""

import os
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─── Constants ────────────────────────────────────────────────────────────────
SHAPE_CLASSES = ["Cross", "Square", "L-Shaped"]
SHAPE_TO_IDX = {s: i for i, s in enumerate(SHAPE_CLASSES)}
IDX_TO_SHAPE = {i: s for i, s in enumerate(SHAPE_CLASSES)}

IMAGE_SIZE = 512          # crop size fed into the model
HEATMAP_SIZE = 128        # output heatmap resolution (IMAGE_SIZE / 4)
HEATMAP_SIGMA = 4         # Gaussian sigma for keypoint heatmap


# ─── Heatmap Utilities ────────────────────────────────────────────────────────

def generate_heatmap(size: int, x: float, y: float, sigma: float) -> np.ndarray:
    """Generate a single Gaussian heatmap for a keypoint."""
    hm = np.zeros((size, size), dtype=np.float32)
    x_int, y_int = int(round(x)), int(round(y))
    if x_int < 0 or y_int < 0 or x_int >= size or y_int >= size:
        return hm

    # Bounding box for the gaussian kernel
    tmp_size = sigma * 3
    ul = [int(x_int - tmp_size), int(y_int - tmp_size)]
    br = [int(x_int + tmp_size + 1), int(y_int + tmp_size + 1)]

    size_h = br[1] - ul[1]
    size_w = br[0] - ul[0]

    # Generate gaussian
    xs = np.arange(0, size_w, 1, np.float32)
    ys = np.arange(0, size_h, 1, np.float32)[:, np.newaxis]
    x0, y0 = size_w // 2, size_h // 2
    g = np.exp(-((xs - x0) ** 2 + (ys - y0) ** 2) / (2 * sigma ** 2))

    # Clip to image bounds
    g_x = max(0, -ul[0]), min(br[0], size) - ul[0]
    g_y = max(0, -ul[1]), min(br[1], size) - ul[1]
    img_x = max(0, ul[0]), min(br[0], size)
    img_y = max(0, ul[1]), min(br[1], size)

    hm[img_y[0]:img_y[1], img_x[0]:img_x[1]] = g[g_y[0]:g_y[1], g_x[0]:g_x[1]]
    return hm


def heatmap_to_coords(heatmap: np.ndarray) -> Tuple[float, float]:
    """Decode heatmap to (x, y) coordinates via soft-argmax."""
    flat_idx = np.argmax(heatmap)
    y = flat_idx // heatmap.shape[1]
    x = flat_idx % heatmap.shape[1]
    return float(x), float(y)


def soft_argmax_2d(heatmap: torch.Tensor) -> torch.Tensor:
    """
    Differentiable soft-argmax for heatmap decoding.
    Input:  (B, 1, H, W)
    Output: (B, 2)  — (x, y) normalised to [0, 1]
    """
    B, _, H, W = heatmap.shape
    heatmap = heatmap.reshape(B, H * W)
    heatmap = torch.softmax(heatmap * 100, dim=-1)   # sharpen
    heatmap = heatmap.reshape(B, H, W)

    # coordinate grids
    xs = torch.linspace(0, 1, W, device=heatmap.device)
    ys = torch.linspace(0, 1, H, device=heatmap.device)

    x_coord = (heatmap.sum(dim=1) * xs).sum(dim=-1)  # (B,)
    y_coord = (heatmap.sum(dim=2) * ys).sum(dim=-1)  # (B,)

    return torch.stack([x_coord, y_coord], dim=-1)    # (B, 2)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class GCPDataset(Dataset):
    """
    Aerial GCP dataset.

    Each sample returns:
        image   : (3, IMAGE_SIZE, IMAGE_SIZE) float32 tensor in [0, 1]
        heatmap : (1, HEATMAP_SIZE, HEATMAP_SIZE) float32 Gaussian heatmap
        kp_norm : (2,) float32 tensor — (x, y) normalised to [0, 1]
        label   : int — shape class index
        meta    : dict with raw path + pixel coords (for eval)
    """

    def __init__(
        self,
        root: str,
        annotations: Dict,
        img_size: int = IMAGE_SIZE,
        heatmap_size: int = HEATMAP_SIZE,
        augment: bool = True,
        cache_images: bool = False,
    ):
        self.root = Path(root)
        self.img_size = img_size
        self.heatmap_size = heatmap_size
        self.augment = augment
        self.cache = {}

        # Build sample list
        self.samples = []
        for rel_path, ann in annotations.items():
            full_path = self.root / rel_path
            if not full_path.exists():
                continue
            self.samples.append({
                "path": full_path,
                "rel_path": rel_path,
                "x": ann["mark"]["x"],
                "y": ann["mark"]["y"],
                "shape": ann["verified_shape"],
            })

        if cache_images:
            print(f"Caching {len(self.samples)} images …")
            for s in self.samples:
                self.cache[str(s["path"])] = cv2.imread(str(s["path"]))

        self.transform_train = self._build_train_transform()
        self.transform_val = self._build_val_transform()

        print(f"Dataset: {len(self.samples)} samples  |  augment={augment}")

    # ── Albumentations pipelines ──────────────────────────────────────────────

    def _build_train_transform(self):
        return A.Compose(
            [
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.4),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.Downscale(scale_min=0.5, scale_max=0.9, p=0.3),
                A.CLAHE(clip_limit=2.0, p=0.3),
                A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
                A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )

    def _build_val_transform(self):
        return A.Compose(
            [
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )

    # ── Crop / resize helpers ─────────────────────────────────────────────────

    def _load_and_crop(self, sample: Dict) -> Tuple[np.ndarray, float, float]:
        """
        Load the full image and return a crop of size `img_size` centred on the
        annotated GCP keypoint.  Returns cropped BGR image and the keypoint
        position *within* the crop.
        """
        key = str(sample["path"])
        if key in self.cache:
            img = self.cache[key].copy()
        else:
            img = cv2.imread(key)
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {key}")

        h, w = img.shape[:2]
        gx, gy = sample["x"], sample["y"]

        half = self.img_size // 2

        # Random jitter during training so the marker isn't always centred
        if self.augment:
            jitter = self.img_size // 4
            jx = random.randint(-jitter, jitter)
            jy = random.randint(-jitter, jitter)
        else:
            jx, jy = 0, 0

        cx = int(round(gx)) + jx
        cy = int(round(gy)) + jy

        x1 = cx - half
        y1 = cy - half
        x2 = x1 + self.img_size
        y2 = y1 + self.img_size

        # Pad if crop goes outside image boundaries
        pad_left = max(0, -x1)
        pad_top  = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bot  = max(0, y2 - h)

        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)

        crop = img[y1c:y2c, x1c:x2c]
        if pad_left or pad_top or pad_right or pad_bot:
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bot, pad_left, pad_right,
                cv2.BORDER_REFLECT_101
            )

        # Make sure it's exactly img_size x img_size
        if crop.shape[0] != self.img_size or crop.shape[1] != self.img_size:
            crop = cv2.resize(crop, (self.img_size, self.img_size))

        # Keypoint in crop coordinates
        kp_x = gx - (cx - half)
        kp_y = gy - (cy - half)

        return crop, kp_x, kp_y

    # ── Geometric augmentations ───────────────────────────────────────────────

    def _geometric_aug(
        self, img: np.ndarray, kp_x: float, kp_y: float
    ) -> Tuple[np.ndarray, float, float]:
        """Apply random flips and 90° rotations."""
        h, w = img.shape[:2]

        # Horizontal flip
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            kp_x = w - 1 - kp_x

        # Vertical flip
        if random.random() < 0.5:
            img = cv2.flip(img, 0)
            kp_y = h - 1 - kp_y

        # Random 90° rotation
        k = random.randint(0, 3)
        for _ in range(k):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            kp_x, kp_y = h - 1 - kp_y, kp_x
            h, w = w, h

        return img, kp_x, kp_y

    # ── __getitem__ ───────────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        crop, kp_x, kp_y = self._load_and_crop(sample)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        if self.augment:
            crop, kp_x, kp_y = self._geometric_aug(crop, kp_x, kp_y)

        # Clamp keypoint inside crop
        kp_x = float(np.clip(kp_x, 0, self.img_size - 1))
        kp_y = float(np.clip(kp_y, 0, self.img_size - 1))

        # Photometric augmentation via Albumentations
        tfm = self.transform_train if self.augment else self.transform_val
        result = tfm(image=crop, keypoints=[(kp_x, kp_y)])
        image_tensor = result["image"]  # (3, H, W)
        kps = result["keypoints"]
        if kps:
            kp_x, kp_y = kps[0][0], kps[0][1]

        # Normalised coords for regression head
        kp_norm = torch.tensor(
            [kp_x / self.img_size, kp_y / self.img_size], dtype=torch.float32
        )

        # Heatmap coords (downsampled)
        scale = self.heatmap_size / self.img_size
        hm_x = kp_x * scale
        hm_y = kp_y * scale
        heatmap = generate_heatmap(self.heatmap_size, hm_x, hm_y, HEATMAP_SIGMA)
        heatmap = torch.from_numpy(heatmap).unsqueeze(0)  # (1, H, W)

        label = SHAPE_TO_IDX[sample["shape"]]

        return {
            "image": image_tensor,
            "heatmap": heatmap,
            "kp_norm": kp_norm,
            "label": torch.tensor(label, dtype=torch.long),
            "meta": {
                "path": str(sample["path"]),
                "rel_path": sample["rel_path"],
                "orig_x": sample["x"],
                "orig_y": sample["y"],
            },
        }

    def __len__(self) -> int:
        return len(self.samples)


# ─── Test Dataset (no labels) ─────────────────────────────────────────────────

class GCPTestDataset(Dataset):
    """Unlabelled test images — returns crops centred on image centre (TTA)."""

    def __init__(self, root: str, img_size: int = IMAGE_SIZE):
        self.root = Path(root)
        self.img_size = img_size
        self.paths = sorted(self.root.rglob("*.JPG")) + \
                     sorted(self.root.rglob("*.jpg")) + \
                     sorted(self.root.rglob("*.png"))
        self.transform = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        print(f"Test dataset: {len(self.paths)} images")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Resize entire image to model input (preserving content)
        img_resized = cv2.resize(img, (self.img_size, self.img_size))
        result = self.transform(image=img_resized)
        image_tensor = result["image"]

        rel_path = str(path.relative_to(self.root))

        return {
            "image": image_tensor,
            "meta": {
                "path": str(path),
                "rel_path": rel_path,
                "orig_w": w,
                "orig_h": h,
            },
        }


# ─── DataLoader factory ───────────────────────────────────────────────────────

def build_dataloaders(
    train_root: str,
    train_annotations: Dict,
    val_split: float = 0.15,
    batch_size: int = 16,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Split annotations into train/val and return DataLoaders."""
    rng = random.Random(seed)
    items = list(train_annotations.items())
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_split))
    val_items = dict(items[:n_val])
    train_items = dict(items[n_val:])

    train_ds = GCPDataset(train_root, train_items, augment=True)
    val_ds   = GCPDataset(train_root, val_items,   augment=False)

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_dl, val_dl
