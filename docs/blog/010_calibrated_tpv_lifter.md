# 010 — True TPVFormer-Style Calibrated 3D-to-2D Lifting & Unclamped Outputs Stop Collapse

## Why

Even when variance regularizers prevented total constant-vector collapse in earlier ablations (Posts 004–009), linear probes predicting `(x, y, z)` coordinates from `TpvViewLifter` still stalled around `R² ≈ 0`. Our investigation traced this to two bottlenecks:

1. **Blind global cross-attention:** `TpvViewLifter` previously initialized blank queries and attended uniformly over flattened multi-camera patches without any 3D-to-2D geometric correspondence, dropping Vision Transformer (ViT) Ridge `R²` from `0.8308` down to `0.1657` (`HW`), `0.0400` (`DH`), and `0.0304` (`WD`) even before training began.
2. **Clamped scale + aggressive online contraction:** A trailing `nn.LayerNorm` (`out_norm`) capped `TpvViewLifter` output spread right before Sketched Isotropic Gaussian Regularization (`SIGReg`), while disabling Exponential Moving Average (`EMA`) and training at `lr = 1e-3` drove features to `std = 0.00024–0.00032`.

## What

We implemented camera-calibrated 3D-to-2D Tri-Perspective View (`TPV`) projection and explicit spatial coordinate embeddings in `TpvViewLifter` (`attn_bias` + bilinear `F.grid_sample`), removed `self.out_norm`, enabled target `EMA` (`use_ema: true`, `ema_momentum: 0.99`), lowered `jepa_lr` to `2.0e-4`, and set `sigreg_weight: 1.0`.

**Headline Measured Results (`BouncingBalls3DDataset`, `256` train / `64` val):**

- **Untrained Step-0 Ridge `R²`:** Jumped from `0.1657 / 0.0400 / 0.0304` to **`0.8371 (HW) / 0.8162 (DH) / 0.8471 (WD)`**.
- **Trained Batch `std` (`200` steps, `sigreg_weight = 1.0`):** Held at **`0.01741 (HW) / 0.01602 (DH) / 0.01631 (WD)`** (well above the `0.005` collapse threshold; `representation_collapse_detected = False`).
- **Trained Geometry Recovery (`200` steps, `sigreg_weight = 1.0`):** AdamW `PlaneProbe R²` rose above step 0 on all three planes (`0.1517 -> 0.2363` on `HW`, `0.1074 -> 0.2110` on `DH`, `0.1201 -> 0.1973` on `WD`), while closed-form Ridge `R²` held at **`0.8410 (HW) / 0.8106 (DH) / 0.8473 (WD)`**.

## How Calibrated 3D-to-2D Lifting Works

1. **3D Reference Pillars:** Each orthogonal grid cell (`HW`, `DH`, `WD`) samples `R = 4` points along its perpendicular axis inside `[-box_bound, +box_bound]`.
2. **Pinhole Projection to `(u, v)`:** Each 3D pillar point is projected onto the 3 calibrated camera views (`origin`, `right`, `up`, `forward`, focal length `1.6`).
3. **Bilinear Sampling + Spatial Attention Bias:** `F.grid_sample` gathers local multi-camera features at the projected `(u, v)` locations, explicit 2D coordinates are added to plane queries and camera tokens, and `MultiHeadCrossAttention` receives `attn_bias = -scale * min_r ||uv_query - uv_patch||²`.
4. **Unclamped Variance:** Removing `self.out_norm` lets `SigRegLoss` directly shape embedding variance across the batch.

## Measured Ablation Table (`256` Train / `64` Val)

| Configuration | Steps | Batch `std` (`HW, DH, WD`) | AdamW `PlaneProbe R²` | Closed-Form Ridge `R²` |
| --- | --- | --- | --- | --- |
| Blind Cross-Attn + `out_norm` (Init) | `0` | `—` | `—` | `0.1657, 0.0400, 0.0304` |
| Blind + `out_norm`, `EMA=False, lr=1e-3, sigreg=0.1` | `100` | `0.00032, 0.00032, 0.00032` | `—` | `-0.0167, -0.0475, -0.0548` |
| **Calibrated 3D-to-2D (Init, No `out_norm`)** | `0` | `0.05339, 0.05087, 0.05148` | `0.1517, 0.1074, 0.1201` | **`0.8371, 0.8162, 0.8471`** |
| Calibrated + `EMA=0.99, lr=2e-4, sigreg=0.1` | `100` | `0.01981, 0.01824, 0.01864` | `0.0349, 0.0154, 0.0100` | `0.8374, 0.8243, 0.8575` |
| Calibrated + `EMA=0.99, lr=2e-4, sigreg=0.1` | `200` | `0.01835, 0.01686, 0.01723` | `0.0617, 0.0347, 0.0168` | `0.8388, 0.8206, 0.8556` |
| **Calibrated + `EMA=0.99, lr=2e-4, sigreg=1.0`** | `100` | `0.02001, 0.01847, 0.01881` | `0.2312, 0.1965, 0.1811` | **`0.8386, 0.8164, 0.8531`** |
| **Calibrated + `EMA=0.99, lr=2e-4, sigreg=1.0`** | `200` | `0.01741, 0.01602, 0.01631` | **`0.2363, 0.2110, 0.1973`** | **`0.8410, 0.8106, 0.8473`** |
| Ablation: `sigreg=1.0 + vicreg_hinge=1.0` | `200` | `0.95708, 0.95991, 0.95606` | `0.2935, 0.0879, 0.3022` | `0.6521, 0.5176, 0.6305` |

## Honest Limits

- Under `sigreg_weight = 1.0`, `std` gently decreases from `0.051–0.053` (step 0) to `0.020` (step 100) and `0.016–0.017` (step 200), so long-horizon runs (`1,000+` steps) still warrant variance monitoring.
- Adding a hard `vicreg_hinge = 1.0` (`relu(0.5 - std)`) pushed `std` near `1.0` but degraded `DH` linear probe (`0.0879`) and Ridge `R²` (`0.5176–0.6521`), whereas `sigreg_weight = 1.0` kept all three planes balanced.
- Camera rig buffers currently assume fixed camera extrinsics matching `BouncingBalls3DDataset`; dynamic camera calibration per scene will pass camera matrices into `forward()`.
