# 016 — Clean LSS-TPV Uplifting & Orthogonal Depth-Distribution Matching Across `HW`, `DH`, and `WD`

## Why

On a clean branch `exp/lss-tpv-depth` off `main`, we implemented **Lift-Splat-Shoot (LSS)** directly on top of our `VisionTransformer` camera encoder—splatting onto **all three orthogonal TPV planes (`HW`, `DH`, `WD`)** rather than BEV alone—and trained masked predictors to match both target latents and target **orthogonal-axis depth distributions** (`P^HW(z|x,y)`, `P^DH(x|y,z)`, `P^WD(y|x,z)` via KL divergence), with **zero** variance or mode-diversity regularizers.

## What

- **`LssTpvViewLifter`** (`src/holo_plane_jepa/nn/lss_tpv_lifter.py`): predicts 12-bin ray depth distributions per camera patch, takes the frustum outer product, unprojects into calibrated 3D coordinates, and bilinearly/trilinearly splats features and 8-bin orthogonal depth histograms onto `HW`, `DH`, and `WD`.
- **`LssTpvJepaModel`** (`src/holo_plane_jepa/models/lss_tpv_jepa_model.py`): masks 50% of each plane and matches predicted latents (`SmoothL1`) + depth distributions (`KL`) per plane.

**Measured Summary (`BouncingBalls3DDataset`, `256` Train / `64` Val, `lr = 2e-4`):**

- **Depth Distributions Converged Cleanly Across All 3 Planes (`600` Steps):** `dKL` dropped `83%–89%` (`HW: 0.374 -> 0.065`, `DH: 0.385 -> 0.041`, `WD: 0.683 -> 0.073`; expected-depth `dMAE = 0.014–0.030`; `camEnt: 0.992 -> 0.908`). `DH` (`x`-depth) matched tightest (`0.036–0.041`) and held highest spread (`0.0155–0.0181`).
- **Representation Collapse:** `std` stayed above `0.005` under `Muon` (`0.0102–0.0181` at step `600`, vs. `AdamW` dropping to `0.0069–0.0111` by step `200`). However, without `SigRegLoss`, adapting `depth_net` eroded Ridge `R²` from `0.824–0.859` (init) to `0.668–0.749` and `PlaneProbe R²` from `0.189–0.341` to `-0.020..+0.006`.
- **Modal Collapse (`RouterCrossPlanePredictor`):** Eval `top1` still collapsed to **`1/4`** on every plane with `cand_cos` rising to `0.270–0.334` by step `600`.
