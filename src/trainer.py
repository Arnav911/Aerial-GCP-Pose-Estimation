"""
Training Engine
===============
Handles the training loop, validation, metrics, and checkpointing.
"""

import os
import math
import time
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from src.model import GCPNet, GCPLoss, build_model
from src.dataset import (
    IDX_TO_SHAPE, SHAPE_TO_IDX, IMAGE_SIZE, HEATMAP_SIZE,
    build_dataloaders, soft_argmax_2d
)


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_pck(
    pred_norm: np.ndarray,  # (N, 2)  normalised [0,1]
    gt_norm:   np.ndarray,  # (N, 2)
    img_size:  int,
    thresholds: List[int] = (10, 25, 50),
) -> Dict[str, float]:
    """Percentage of Correct Keypoints at various pixel thresholds."""
    pred_px = pred_norm * img_size
    gt_px   = gt_norm   * img_size
    dist = np.linalg.norm(pred_px - gt_px, axis=-1)  # (N,)
    results = {}
    for t in thresholds:
        results[f"pck@{t}"] = float((dist <= t).mean())
    results["mean_dist"] = float(dist.mean())
    return results


def decode_heatmap_batch(heatmap: torch.Tensor) -> torch.Tensor:
    """
    Soft-argmax decode from heatmap → normalised (x,y).
    Input:  (B, 1, H, W)
    Output: (B, 2)
    """
    return soft_argmax_2d(heatmap)


def fuse_predictions(
    hm_pred: torch.Tensor,    # (B, 2) from heatmap soft-argmax
    reg_pred: torch.Tensor,   # (B, 2) direct regression
    alpha: float = 0.5,
) -> torch.Tensor:
    """Weighted combination of heatmap + regression predictions."""
    return alpha * hm_pred + (1 - alpha) * reg_pred


# ─── Trainer ──────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(
        self,
        model:      GCPNet,
        train_dl:   DataLoader,
        val_dl:     DataLoader,
        device:     str    = "cuda",
        lr:         float  = 3e-4,
        epochs:     int    = 50,
        output_dir: str    = "outputs/",
        backbone_lr_scale: float = 0.1,   # backbone LR = lr * scale
    ):
        self.model  = model
        self.train_dl = train_dl
        self.val_dl   = val_dl
        self.device   = device
        self.epochs   = epochs
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── Loss ──────────────────────────────────────────────────────────────
        self.criterion = GCPLoss(w_hm=1.0, w_reg=5.0, w_cls=1.0)

        # ── Optimiser — differential LR ───────────────────────────────────────
        backbone_params, head_params = self._split_params()
        self.optimiser = AdamW([
            {"params": backbone_params, "lr": lr * backbone_lr_scale},
            {"params": head_params,     "lr": lr},
        ], weight_decay=1e-4)

        # ── Scheduler ────────────────────────────────────────────────────────
        total_steps = epochs * len(train_dl)
        self.scheduler = OneCycleLR(
            self.optimiser,
            max_lr=[lr * backbone_lr_scale, lr],
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="cos",
        )

        # ── State ─────────────────────────────────────────────────────────────
        self.best_score = -math.inf
        self.history: List[Dict] = []
        self.scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    def _split_params(self):
        """Separate backbone parameters from head parameters."""
        backbone_param_ids = set()
        for name, p in self.model.named_parameters():
            if any(x in name for x in [
                "stem", "layer", "eff_stage",
                "lat2", "lat3",  # lateral adapters belong to decoder
            ]):
                if not any(x in name for x in ["lat2", "lat3"]):
                    backbone_param_ids.add(id(p))

        backbone_params = [p for p in self.model.parameters()
                           if id(p) in backbone_param_ids and p.requires_grad]
        head_params     = [p for p in self.model.parameters()
                           if id(p) not in backbone_param_ids and p.requires_grad]
        return backbone_params, head_params

    # ── Training step ─────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> Dict:
        self.model.train()
        total_loss = 0.0
        loss_breakdown = {"hm": 0.0, "reg": 0.0, "cls": 0.0}
        t0 = time.time()

        for batch in self.train_dl:
            images    = batch["image"].to(self.device)
            heatmaps  = batch["heatmap"].to(self.device)
            kp_norms  = batch["kp_norm"].to(self.device)
            labels    = batch["label"].to(self.device)

            self.optimiser.zero_grad()
            with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                outputs = self.model(images)
                losses  = self.criterion(outputs, heatmaps, kp_norms, labels)

            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimiser)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.scaler.step(self.optimiser)
            self.scaler.update()
            self.scheduler.step()

            total_loss += losses["total"].item()
            for k in loss_breakdown:
                loss_breakdown[k] += losses[k].item()

        n = len(self.train_dl)
        elapsed = time.time() - t0
        return {
            "loss":     total_loss / n,
            "loss_hm":  loss_breakdown["hm"]  / n,
            "loss_reg": loss_breakdown["reg"] / n,
            "loss_cls": loss_breakdown["cls"] / n,
            "time_s":   elapsed,
        }

    # ── Validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self) -> Dict:
        self.model.eval()
        all_pred_norm = []
        all_gt_norm   = []
        all_pred_cls  = []
        all_gt_cls    = []
        total_loss    = 0.0

        for batch in self.val_dl:
            images   = batch["image"].to(self.device)
            heatmaps = batch["heatmap"].to(self.device)
            kp_norms = batch["kp_norm"].to(self.device)
            labels   = batch["label"].to(self.device)

            with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                outputs = self.model(images)
                losses  = self.criterion(outputs, heatmaps, kp_norms, labels)

            total_loss += losses["total"].item()

            # Decode keypoints
            hm_pred  = decode_heatmap_batch(outputs["heatmap"])  # (B,2)
            reg_pred = outputs["kp_reg"]                          # (B,2)
            fused    = fuse_predictions(hm_pred, reg_pred, alpha=0.4)

            all_pred_norm.append(fused.cpu().numpy())
            all_gt_norm.append(kp_norms.cpu().numpy())

            pred_cls = outputs["cls_logit"].argmax(dim=-1).cpu().numpy()
            all_pred_cls.extend(pred_cls.tolist())
            all_gt_cls.extend(labels.cpu().numpy().tolist())

        all_pred_norm = np.concatenate(all_pred_norm, axis=0)
        all_gt_norm   = np.concatenate(all_gt_norm,   axis=0)

        pck = compute_pck(all_pred_norm, all_gt_norm, img_size=IMAGE_SIZE)
        f1  = f1_score(all_gt_cls, all_pred_cls, average="macro", zero_division=0)

        return {
            "loss":      total_loss / len(self.val_dl),
            **pck,
            "macro_f1":  f1,
            "score":     pck["pck@25"] + f1,   # combined optimisation target
        }

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, metrics: Dict, tag: str = "best"):
        ckpt = {
            "epoch":   epoch,
            "state":   self.model.state_dict(),
            "metrics": metrics,
        }
        path = self.output_dir / f"model_{tag}.pth"
        torch.save(ckpt, path)
        print(f"  ✓ Checkpoint saved → {path}")

    # ── Main fit loop ─────────────────────────────────────────────────────────

    def fit(self):
        print(f"\n{'='*60}")
        print(f"  Training for {self.epochs} epochs on {self.device}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.epochs + 1):
            train_metrics = self._train_epoch(epoch)
            val_metrics   = self._val_epoch()

            record = {"epoch": epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
            self.history.append(record)

            # ── Console log ───────────────────────────────────────────────────
            print(
                f"Epoch {epoch:03d}/{self.epochs}  "
                f"loss={train_metrics['loss']:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"pck@10={val_metrics['pck@10']:.3f}  "
                f"pck@25={val_metrics['pck@25']:.3f}  "
                f"f1={val_metrics['macro_f1']:.3f}  "
                f"score={val_metrics['score']:.3f}  "
                f"({train_metrics['time_s']:.1f}s)"
            )

            # ── Checkpointing ─────────────────────────────────────────────────
            if val_metrics["score"] > self.best_score:
                self.best_score = val_metrics["score"]
                self._save_checkpoint(epoch, val_metrics, tag="best")

            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_metrics, tag=f"epoch{epoch:03d}")

        # Save training history
        history_path = self.output_dir / "history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"\nTraining complete. Best score: {self.best_score:.4f}")
        print(f"History saved → {history_path}")


# ─── Utility: load checkpoint ────────────────────────────────────────────────

def load_checkpoint(model: GCPNet, ckpt_path: str, device: str = "cuda") -> Dict:
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state"])
    print(f"Loaded checkpoint from {ckpt_path}  (epoch {ckpt.get('epoch', '?')})")
    return ckpt.get("metrics", {})
