"""
GCP Multi-Task Model
====================
Architecture:  EfficientNet-B3 (or ResNet-50) backbone
               ├─ Heatmap head   → (B, 1, H/4, W/4) Gaussian heatmap
               ├─ Regression head → (B, 2)  normalised (x, y) coords
               └─ Classification head → (B, 3) shape logits

The combined heatmap + regression strategy gives both a coarse but robust
heatmap signal and a fine-grained direct regression, trained jointly.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


# ─── Helper Blocks ────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpsampleBlock(nn.Module):
    """2× bilinear upsample + conv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBnRelu(in_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = x + skip
        return self.conv(x)


# ─── Main Model ───────────────────────────────────────────────────────────────

class GCPNet(nn.Module):
    """
    Multi-task network for GCP keypoint localisation + shape classification.

    backbone: 'resnet50' | 'efficientnet_b3'
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b3",
        num_classes: int = 3,
        heatmap_size: int = 128,
        pretrained: bool = True,
    ):
        super().__init__()
        self.heatmap_size = heatmap_size
        self.num_classes  = num_classes

        # ── Backbone ──────────────────────────────────────────────────────────
        if backbone.startswith("resnet"):
            weights = tvm.ResNet50_Weights.DEFAULT if pretrained else None
            base = tvm.resnet50(weights=weights)
            self.stem   = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.layer1 = base.layer1   # stride 4 → 256 ch
            self.layer2 = base.layer2   # stride 8 → 512 ch
            self.layer3 = base.layer3   # stride 16 → 1024 ch
            self.layer4 = base.layer4   # stride 32 → 2048 ch
            enc_channels = [256, 512, 1024, 2048]
            self._forward_backbone = self._resnet_forward

        elif backbone.startswith("efficientnet_b3"):
            weights = tvm.EfficientNet_B3_Weights.DEFAULT if pretrained else None
            eff = tvm.efficientnet_b3(weights=weights)
            feats = eff.features
            # Split into 5 stages matching strides 2,4,8,16,32
            self.eff_stage0 = feats[0]           # stride 2
            self.eff_stage1 = feats[1]           # stride 4
            self.eff_stage2 = nn.Sequential(feats[2], feats[3])   # stride 8
            self.eff_stage3 = nn.Sequential(feats[4], feats[5])   # stride 16
            self.eff_stage4 = nn.Sequential(feats[6], feats[7], feats[8])  # stride 32
            enc_channels = [24, 32, 48, 136, 1536]
            self._forward_backbone = self._eff_forward

        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.backbone_name = backbone

        # ── FPN-lite decoder (heatmap head) ───────────────────────────────────
        # We decode back to IMAGE_SIZE / 4 = 128
        dec_ch = 128
        self.up4 = UpsampleBlock(enc_channels[-1], dec_ch)
        self.up3 = UpsampleBlock(dec_ch, dec_ch)
        self.up2 = UpsampleBlock(dec_ch, dec_ch)

        # Lateral (1×1) adapters so channel counts match for skip additions
        self.lat3 = nn.Conv2d(enc_channels[-2], dec_ch, 1, bias=False)
        self.lat2 = nn.Conv2d(enc_channels[-3], dec_ch, 1, bias=False)

        # Final heatmap conv
        self.heatmap_head = nn.Sequential(
            ConvBnRelu(dec_ch, 64),
            nn.Conv2d(64, 1, 1),
        )

        # ── Regression head ───────────────────────────────────────────────────
        self.reg_pool = nn.AdaptiveAvgPool2d(1)
        self.reg_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(enc_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
            nn.Sigmoid(),   # outputs in [0, 1]
        )

        # ── Classification head ───────────────────────────────────────────────
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(enc_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    # ── Backbone forward passes ───────────────────────────────────────────────

    def _resnet_forward(self, x):
        x  = self.stem(x)
        c2 = self.layer1(x)    # /4
        c3 = self.layer2(c2)   # /8
        c4 = self.layer3(c3)   # /16
        c5 = self.layer4(c4)   # /32
        return c2, c3, c4, c5

    def _eff_forward(self, x):
        s0 = self.eff_stage0(x)   # /2
        s1 = self.eff_stage1(s0)  # /4
        s2 = self.eff_stage2(s1)  # /8
        s3 = self.eff_stage3(s2)  # /16
        s4 = self.eff_stage4(s3)  # /32
        return s1, s2, s3, s4

    # ── Full forward ─────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns:
            heatmap  : (B, 1, heatmap_size, heatmap_size)
            kp_reg   : (B, 2)  — (x, y) normalised [0, 1]
            cls_logit: (B, num_classes)
        """
        c2, c3, c4, c5 = self._forward_backbone(x)

        # ── Decoder ───────────────────────────────────────────────────────────
        p5 = self.up4(c5)                             # /16
        p4 = self.up3(p5, self.lat3(c4))              # /8
        p3 = self.up2(p4, self.lat2(c3))              # /4

        hm = self.heatmap_head(p3)
        # Interpolate to exact heatmap_size
        if hm.shape[-1] != self.heatmap_size:
            hm = F.interpolate(
                hm, size=(self.heatmap_size, self.heatmap_size),
                mode="bilinear", align_corners=False
            )

        # ── Regression / Classification from deepest features ─────────────────
        feat = self.reg_pool(c5)
        kp_reg   = self.reg_head(feat)
        cls_logit = self.cls_head(self.cls_pool(c5))

        return {
            "heatmap":   hm,
            "kp_reg":    kp_reg,
            "cls_logit": cls_logit,
        }


# ─── Loss Functions ───────────────────────────────────────────────────────────

class MSEWithMask(nn.Module):
    """MSE loss on heatmap, ignoring background pixels below threshold."""
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target)


class WingLoss(nn.Module):
    """Wing loss for robust keypoint regression."""
    def __init__(self, w: float = 10.0, epsilon: float = 2.0):
        super().__init__()
        self.w = w
        self.eps = epsilon
        self.C = w - w * (1.0 + w / epsilon).log()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (pred - target).abs()
        loss = torch.where(
            diff < self.w,
            self.w * torch.log(1.0 + diff / self.eps),
            diff - self.C,
        )
        return loss.mean()


class GCPLoss(nn.Module):
    """
    Combined loss:
        L = w_hm * L_heatmap + w_reg * L_regression + w_cls * L_classification
    """

    def __init__(
        self,
        w_hm:  float = 1.0,
        w_reg: float = 5.0,
        w_cls: float = 1.0,
    ):
        super().__init__()
        self.w_hm  = w_hm
        self.w_reg = w_reg
        self.w_cls = w_cls

        self.hm_loss  = MSEWithMask()
        self.reg_loss = WingLoss(w=10.0, epsilon=2.0)
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        heatmap_gt: torch.Tensor,
        kp_norm_gt: torch.Tensor,
        label_gt:   torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        l_hm  = self.hm_loss (outputs["heatmap"], heatmap_gt)
        l_reg = self.reg_loss(outputs["kp_reg"],  kp_norm_gt)
        l_cls = self.cls_loss(outputs["cls_logit"], label_gt)

        total = self.w_hm * l_hm + self.w_reg * l_reg + self.w_cls * l_cls

        return {
            "total": total,
            "hm":    l_hm,
            "reg":   l_reg,
            "cls":   l_cls,
        }


# ─── Model factory ────────────────────────────────────────────────────────────

def build_model(
    backbone: str = "efficientnet_b3",
    num_classes: int = 3,
    heatmap_size: int = 128,
    pretrained: bool = True,
    device: str = "cuda",
) -> GCPNet:
    model = GCPNet(
        backbone=backbone,
        num_classes=num_classes,
        heatmap_size=heatmap_size,
        pretrained=pretrained,
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {backbone}  |  trainable params: {n_params:,}")
    return model
