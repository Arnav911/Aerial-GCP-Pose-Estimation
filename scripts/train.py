"""
Training Entry Point
====================
Run from the project root:

    python scripts/train.py \
        --train_dir  path/to/train_dataset \
        --labels     path/to/train_dataset/curated_gcp_marks.json \
        --output_dir outputs/ \
        --backbone   efficientnet_b3 \
        --epochs     60 \
        --batch_size 16 \
        --lr         3e-4
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import build_dataloaders
from src.model import build_model
from src.trainer import Trainer


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="GCP Pose Estimation — Training")

    # Data
    parser.add_argument("--train_dir",  type=str, required=True)
    parser.add_argument("--labels",     type=str, required=True,
                        help="Path to curated_gcp_marks.json")
    parser.add_argument("--val_split",  type=float, default=0.15)

    # Model
    parser.add_argument("--backbone",   type=str, default="efficientnet_b3",
                        choices=["resnet50", "efficientnet_b3"])
    parser.add_argument("--img_size",   type=int, default=512)
    parser.add_argument("--hm_size",    type=int, default=128)

    # Training
    parser.add_argument("--epochs",     type=int,   default=60)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=3e-4)
    parser.add_argument("--num_workers",type=int,   default=4)
    parser.add_argument("--seed",       type=int,   default=42)

    # Misc
    parser.add_argument("--output_dir", type=str,   default="outputs/")
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume",     type=str,   default=None,
                        help="Path to checkpoint to resume from")

    args = parser.parse_args()
    set_seed(args.seed)

    print(f"\n{'='*60}")
    print("  GCP Pose Estimation — Training")
    print(f"{'='*60}")
    print(f"  backbone  : {args.backbone}")
    print(f"  img_size  : {args.img_size}")
    print(f"  epochs    : {args.epochs}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  lr        : {args.lr}")
    print(f"  device    : {args.device}")
    print(f"{'='*60}\n")

    # ── Load annotations ──────────────────────────────────────────────────────
    with open(args.labels) as f:
        annotations = json.load(f)
    print(f"Loaded {len(annotations)} annotations from {args.labels}")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_dl, val_dl = build_dataloaders(
        train_root=args.train_dir,
        train_annotations=annotations,
        val_split=args.val_split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(
        backbone=args.backbone,
        num_classes=3,
        heatmap_size=args.hm_size,
        pretrained=True,
        device=args.device,
    )

    if args.resume:
        from src.trainer import load_checkpoint
        load_checkpoint(model, args.resume, args.device)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_dl=train_dl,
        val_dl=val_dl,
        device=args.device,
        lr=args.lr,
        epochs=args.epochs,
        output_dir=args.output_dir,
    )

    trainer.fit()


if __name__ == "__main__":
    main()
