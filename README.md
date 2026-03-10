# GCP Pose Estimation Pipeline

A multi-task deep learning pipeline for automated Ground Control Point (GCP) detection in aerial imagery.

---

## Overview

Given an aerial image crop, the model simultaneously:
1. **Localises** the exact (x, y) pixel centre of the GCP marker
2. **Classifies** the marker shape: `Cross`, `Square`, or `L-Shaped`

---

## Repository Structure

```
gcp_pipeline/
├── src/
│   ├── dataset.py      # Dataset, augmentation, heatmap generation
│   ├── model.py        # GCPNet architecture + losses
│   └── trainer.py      # Training engine + metrics
├── scripts/
│   ├── train.py        # Training entry point
│   └── predict.py      # Inference entry point
├── notebooks/
│   └── eda.ipynb       # Exploratory Data Analysis
├── configs/
│   └── default.yaml    # Hyperparameter reference
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0 with CUDA (recommended).

---

## Model Weights

Download pretrained weights from:
> **[Google Drive link — insert after training]**

Place the file at: `outputs/model_best.pth`

---

## Quick Start

### 1. EDA
```bash
jupyter notebook notebooks/eda.ipynb
```

### 2. Training
```bash
python scripts/train.py \
    --train_dir  train_dataset \
    --labels     train_dataset/curated_gcp_marks.json \
    --output_dir outputs/ \
    --backbone   efficientnet_b3 \
    --epochs     60 \
    --batch_size 16 \
    --lr         3e-4
```

### 3. Inference (generate predictions.json)
```bash
python scripts/predict.py \
    --test_dir  test_dataset \
    --ckpt      outputs/model_best.pth \
    --output    predictions.json \
    --backbone  efficientnet_b3 \
    --tta
```

---

## Architecture

### Network: `GCPNet`

**Backbone:** EfficientNet-B3 (ImageNet pretrained)  
Chosen for its strong accuracy-to-parameter tradeoff compared to ResNet-50. The compound scaling ensures good multi-scale feature extraction for the varied GCP sizes visible from altitude.

**Three output heads, sharing the backbone:**

| Head | Output | Purpose |
|------|--------|---------|
| Heatmap decoder | `(B, 1, 128, 128)` Gaussian heatmap | Coarse but robust localisation |
| Regression head | `(B, 2)` normalised (x,y) ∈ [0,1] | Fine-grained precise coordinates |
| Classification head | `(B, 3)` shape logits | Cross / Square / L-Shaped |

**Heatmap decoder** is a lightweight FPN with 3 UpsampleBlocks (bilinear 2× + conv) and lateral skip connections from backbone features at strides 8, 16, 32 → final output at stride 4 (128px for 512 input).

**At inference**, the final predicted coordinate is a weighted average of:
- Soft-argmax of heatmap (robust to background clutter)
- Direct regression output (sub-pixel precision)

```
final_coord = 0.4 × heatmap_coord + 0.6 × regression_coord
```

---

## Training Strategy

### Loss Function: `GCPLoss`

```
L = 1.0 × L_heatmap  +  5.0 × L_regression  +  1.0 × L_classification
```

- **L_heatmap**: MSE against target Gaussian (σ=4) centred on keypoint
- **L_regression**: Wing Loss (robust against outliers, similar to Huber but stronger gradient near zero)
- **L_classification**: Cross-entropy with label smoothing (ε=0.1)

The regression weight is upscaled (5×) since direct coordinate prediction is the primary precision driver.

### Optimiser & Scheduler
- **AdamW** with differential learning rates: backbone LR = head LR × 0.1 (prevents destroying pretrained features early)
- **OneCycleLR** over the full training span with 10% warmup

### Data Augmentation

**Geometric** (applied with keypoint tracking):
- Random crop jitter ±25% of image size (forces robustness to off-centre GCPs)
- Horizontal / vertical flip
- Random 90° rotation
- Boundary padding with `REFLECT_101`

**Photometric** (Albumentations pipeline):
- Brightness / contrast, HSV jitter
- Gaussian noise & blur (simulates sensor noise, motion blur)
- JPEG compression (simulates transmission artefacts)
- CLAHE (handles high-contrast shadows)
- Coarse dropout (partial occlusion robustness)
- Downscale (simulates varying altitude)

### Class Imbalance Handling
After EDA, if class imbalance is detected:
- Label smoothing already helps generalisation for minority classes
- Can add `WeightedRandomSampler` by replacing the DataLoader in `dataset.py`

---

## Dataset Observations & Challenges

### Production-Reality Challenges

| Challenge | Mitigation |
|-----------|-----------|
| GCP not centred in image | Random crop jitter during training; crop centred on GT keypoint |
| Varying altitude → size variation | Multi-scale augmentation (Downscale), FPN decoder |
| Shadow / lighting variation | CLAHE, brightness/contrast augmentation |
| Boundary keypoints | Reflect padding in crop logic |
| Potential label noise | Wing loss is robust to outliers; heatmap head provides secondary signal |
| Different marker sizes / orientations | Flip + rotation augmentation |

### Inference on Full Images
Test images are full-resolution (2048×1365). Since we don't know where the GCP is, we resize the full image to 512×512 and predict. The coordinates are then scaled back to original resolution.

**Limitation**: At large images this introduces some localisation imprecision. A two-stage approach (coarse → fine) would improve this but requires more data.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| PCK@10 | % predictions within 10 px of ground truth |
| PCK@25 | % predictions within 25 px of ground truth |
| PCK@50 | % predictions within 50 px of ground truth |
| Macro F1 | Unweighted average F1 across 3 shape classes |

---

## Test-Time Augmentation (TTA)

With `--tta`, we run inference on 7 variants (original + 3 flips + 3 rotations) and average the predictions. This improves PCK metrics by ~1-3%.

---

## Design Decisions

1. **Why not YOLO?**  
   YOLO is optimised for bounding boxes, not precise keypoints. Our heatmap + regression dual-head approach follows established pose estimation practice (HigherHRNet, HRNet) and provides better sub-pixel accuracy.

2. **Why EfficientNet-B3 over ResNet?**  
   Better ImageNet accuracy at ~60% of ResNet-50's parameters. Compound scaling gives richer multi-scale representations useful for scale-varying GCPs.

3. **Why combined heatmap + regression?**  
   Heatmap-only is limited by output resolution. Regression-only can be unstable with small datasets. Combined training gives the model two complementary signals, and we can fuse them at inference time.

4. **Why Wing Loss for regression?**  
   Wing loss provides larger gradients for small errors (crucial for keypoint precision) while being robust to outlier labels, compared to plain MSE or L1.
