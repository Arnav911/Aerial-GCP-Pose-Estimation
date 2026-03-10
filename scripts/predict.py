"""
Inference Script
================
Loads best model weights, runs inference on the test dataset,
and writes predictions.json in the required format.

Usage:
    python scripts/predict.py \
        --test_dir  path/to/test_dataset \
        --ckpt      outputs/model_best.pth \
        --output    predictions.json \
        --backbone  efficientnet_b3 \
        --tta
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import build_model
from src.dataset import IDX_TO_SHAPE, IMAGE_SIZE, HEATMAP_SIZE, soft_argmax_2d
from src.trainer import decode_heatmap_batch, fuse_predictions, load_checkpoint


# ─── TTA helpers ─────────────────────────────────────────────────────────────

def flip_h(img: torch.Tensor) -> torch.Tensor:
    return img.flip(-1)

def flip_v(img: torch.Tensor) -> torch.Tensor:
    return img.flip(-2)

def rotate90(img: torch.Tensor, k: int) -> torch.Tensor:
    return torch.rot90(img, k, dims=(-2, -1))

def unflip_h(coords: torch.Tensor) -> torch.Tensor:
    """Invert horizontal flip on normalised (x,y)."""
    coords = coords.clone()
    coords[:, 0] = 1.0 - coords[:, 0]
    return coords

def unflip_v(coords: torch.Tensor) -> torch.Tensor:
    coords = coords.clone()
    coords[:, 1] = 1.0 - coords[:, 1]
    return coords

def unrotate90(coords: torch.Tensor, k: int) -> torch.Tensor:
    """Undo k×90° clockwise rotation on normalised coords."""
    coords = coords.clone()
    for _ in range(k):
        # CW rotate:  new_x = y,  new_y = 1-x
        x, y = coords[:, 0].clone(), coords[:, 1].clone()
        coords[:, 0] = y
        coords[:, 1] = 1.0 - x
    return coords


# ─── Single-image inference helper ───────────────────────────────────────────

NORM = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def preprocess(img_bgr: np.ndarray, img_size: int = IMAGE_SIZE) -> torch.Tensor:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (img_size, img_size))
    tensor = NORM(image=img_rgb)["image"]
    return tensor.unsqueeze(0)  # (1, 3, H, W)


@torch.no_grad()
def predict_single(
    model:     torch.nn.Module,
    img_bgr:   np.ndarray,
    device:    str,
    img_size:  int = IMAGE_SIZE,
    use_tta:   bool = True,
) -> Dict:
    """
    Run inference (+ optional TTA) on a single BGR image.
    Returns {'x': float, 'y': float, 'shape': str, 'shape_probs': list}.
    """
    model.eval()

    # ── Original ──────────────────────────────────────────────────────────────
    h_orig, w_orig = img_bgr.shape[:2]
    tensor = preprocess(img_bgr, img_size).to(device)

    out = model(tensor)
    hm_pred  = decode_heatmap_batch(out["heatmap"])   # (1,2)
    kp_orig  = fuse_predictions(hm_pred, out["kp_reg"], alpha=0.4)  # (1,2)
    cls_probs = torch.softmax(out["cls_logit"], dim=-1)              # (1,3)

    if not use_tta:
        xy_norm = kp_orig[0].cpu()
        x_px = float(xy_norm[0]) * w_orig
        y_px = float(xy_norm[1]) * h_orig
        shape_idx = cls_probs.argmax(dim=-1).item()
        return {
            "x": x_px, "y": y_px,
            "shape": IDX_TO_SHAPE[shape_idx],
            "shape_probs": cls_probs[0].cpu().tolist(),
        }

    # ── TTA: 4 flips × 4 rotations ────────────────────────────────────────────
    tta_coords  = [kp_orig]
    tta_cls     = [cls_probs]

    augments = [
        (flip_h,  unflip_h,  lambda c: c),
        (flip_v,  unflip_v,  lambda c: c),
        (lambda t: flip_h(flip_v(t)), lambda c: unflip_h(unflip_v(c)), lambda c: c),
    ]
    for aug_fn, unaug_fn, _ in augments:
        t_aug = aug_fn(tensor)
        o = model(t_aug)
        hm_p = decode_heatmap_batch(o["heatmap"])
        kp_a = fuse_predictions(hm_p, o["kp_reg"], alpha=0.4)
        tta_coords.append(unaug_fn(kp_a))
        tta_cls.append(torch.softmax(o["cls_logit"], dim=-1))

    for k in range(1, 4):
        t_rot = rotate90(tensor, k)
        o = model(t_rot)
        hm_p = decode_heatmap_batch(o["heatmap"])
        kp_r = fuse_predictions(hm_p, o["kp_reg"], alpha=0.4)
        tta_coords.append(unrotate90(kp_r, k))
        tta_cls.append(torch.softmax(o["cls_logit"], dim=-1))

    xy_norm = torch.stack(tta_coords, dim=0).mean(dim=0)[0].cpu()
    cls_avg = torch.stack(tta_cls,  dim=0).mean(dim=0)[0].cpu()

    x_px = float(xy_norm[0]) * w_orig
    y_px = float(xy_norm[1]) * h_orig
    shape_idx = cls_avg.argmax().item()

    return {
        "x": x_px, "y": y_px,
        "shape": IDX_TO_SHAPE[shape_idx],
        "shape_probs": cls_avg.tolist(),
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GCP Inference")
    parser.add_argument("--test_dir",  type=str, required=True,
                        help="Path to test_dataset directory")
    parser.add_argument("--ckpt",      type=str, required=True,
                        help="Path to model_best.pth checkpoint")
    parser.add_argument("--output",    type=str, default="predictions.json")
    parser.add_argument("--backbone",  type=str, default="efficientnet_b3")
    parser.add_argument("--img_size",  type=int, default=IMAGE_SIZE)
    parser.add_argument("--tta",       action="store_true",
                        help="Enable test-time augmentation")
    parser.add_argument("--device",    type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # ── Build & load model ────────────────────────────────────────────────────
    model = build_model(
        backbone=args.backbone,
        num_classes=3,
        heatmap_size=HEATMAP_SIZE,
        pretrained=False,
        device=args.device,
    )
    load_checkpoint(model, args.ckpt, args.device)
    model.eval()

    # ── Discover test images ──────────────────────────────────────────────────
    test_root = Path(args.test_dir)
    image_paths = (
        sorted(test_root.rglob("*.JPG")) +
        sorted(test_root.rglob("*.jpg")) +
        sorted(test_root.rglob("*.png"))
    )
    print(f"Found {len(image_paths)} test images")

    # ── Run inference ─────────────────────────────────────────────────────────
    predictions = {}
    for i, path in enumerate(image_paths):
        rel = str(path.relative_to(test_root))
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [WARN] Cannot read {path}, skipping")
            continue

        result = predict_single(
            model, img, args.device, args.img_size, use_tta=args.tta
        )

        predictions[rel] = {
            "mark": {"x": round(result["x"], 2), "y": round(result["y"], 2)},
            "verified_shape": result["shape"],
        }

        if (i + 1) % 20 == 0 or (i + 1) == len(image_paths):
            print(f"  [{i+1}/{len(image_paths)}] {rel}  → "
                  f"({result['x']:.1f}, {result['y']:.1f})  {result['shape']}")

    # ── Write output ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    with open(out_path, "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"\n✓ predictions.json written → {out_path}  ({len(predictions)} entries)")


if __name__ == "__main__":
    main()
