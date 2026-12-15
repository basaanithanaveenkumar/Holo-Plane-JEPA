# 015 — Default `MuonAdamWOptimizer`, Per-Parameter TensorBoard Telemetry & 10,000-Step Study

## Why

In Post 014 (`AdamW`, zero regularizers), `lr = 1e-3` pushed `std` near the `0.005` collapse floor (`0.0057–0.0065`), `PlaneProbe R²` went negative, and `cand_cos` climbed to `0.63–0.68` under `lr = 2e-4`. After evaluating `RelaxedWtaLoss` (`1/4` routing without an explicit balance constraint) and documenting remaining anti-cloning alternatives in `docs/architecture/anti_modal_collapse_alternatives.md`, we made `Muon` (`MuonAdamWOptimizer`) the default optimizer, built `TensorBoardExperimentLogger` to log every named parameter and collapse metric, logged the prior `200..2,000` AdamW table, and retriggered the `tpv_jepa_layer_freeze_no_tricks` experiment for **`10,000` steps**.

## What

- **`MuonAdamWOptimizer`** (`src/holo_plane_jepa/training/muon_adamw_optimizer.py`): `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")` for all 2D weight matrices + `AdamW` for 1D/3D/4D parameters; default in `configs/base.yaml` and `PlaneCollapseEvaluator`.
- **`TensorBoardExperimentLogger`** (`src/holo_plane_jepa/training/tensorboard_logger.py`): logs scalar training losses, eval metrics, reference tables (`runs/adamw_2000step_ref_lr*`), and `param_norm`, `param_std`, `grad_norm`, `params`, and `grads` histograms for every named parameter across `10,000` steps (`runs/muon_10k_lr2e-4`, `runs/muon_10k_lr1e-3`).

**Headline `10,000`-Step Outcome (Zero Regularizers, Calibrated Lifter + Layer Freeze):**

- **At `lr = 1e-3` (Step `10,000`):** `std = 0.01819 / 0.01554 / 0.01644` (`~3x` higher than AdamW at `2,000`), `Ridge R² = 0.862 / 0.843 / 0.871`, positive `PlaneProbe R² = 0.064 / 0.060 / 0.047`, eval `top1 = 2/4, 3/4, 3/4`, `cand_cos = 0.534 / 0.511 / 0.468`.
- **At `lr = 2e-4` (Step `10,000`):** `std = 0.02879 / 0.02614 / 0.02687`, `Ridge R² = 0.846 / 0.832 / 0.859`, `PlaneProbe R² = 0.047 / 0.017 / 0.019`, eval `top1 = 2/4, 2/4, 2/4`, `cand_cos = 0.376 / 0.440 / 0.448`.

## `10,000`-Step Muon Table (`global + matched`, `use_ema = false`)

| LR | Step | `std` (`HW, DH, WD`) | Ridge `R²` | `PlaneProbe R²` | Eval `top1` | `cand_cos` |
| --- | --- | --- | --- | --- | --- | --- |
| `2e-4` | `200` | `0.04887, 0.04625, 0.04694` | `0.832, 0.816, 0.853` | `0.141, 0.141, 0.131` | `3/4, 2/4, 3/4` | `-0.022, 0.042, 0.040` |
| `2e-4` | `2000` | `0.03793, 0.03509, 0.03587` | `0.838, 0.826, 0.855` | `0.118, 0.087, 0.084` | `1/4, 2/4, 1/4` | `-0.075, -0.010, 0.044` |
| `2e-4` | `6000` | `0.03146, 0.02866, 0.02943` | `0.848, 0.831, 0.857` | `0.071, 0.059, 0.040` | `2/4, 2/4, 2/4` | `0.208, 0.283, 0.308` |
| `2e-4` | `10000` | `0.02879, 0.02614, 0.02687` | `0.846, 0.832, 0.859` | `0.047, 0.017, 0.019` | `2/4, 2/4, 2/4` | `0.376, 0.440, 0.448` |
| `1e-3` | `200` | `0.03278, 0.02984, 0.03064` | `0.844, 0.834, 0.858` | `0.160, 0.109, 0.090` | `1/4, 1/4, 1/4` | `-0.062, -0.004, 0.014` |
| `1e-3` | `2000` | `0.01954, 0.01700, 0.01781` | `0.853, 0.842, 0.872` | `0.069, 0.051, 0.041` | `2/4, 2/4, 3/4` | `0.373, 0.414, 0.431` |
| `1e-3` | `6000` | `0.01631, 0.01399, 0.01473` | `0.859, 0.838, 0.866` | `0.055, 0.039, 0.027` | `2/4, 2/4, 2/4` | `0.543, 0.542, 0.536` |
| `1e-3` | `10000` | **`0.01819, 0.01554, 0.01644`** | **`0.862, 0.843, 0.871`** | **`0.064, 0.060, 0.047`** | **`2/4, 3/4, 3/4`** | `0.534, 0.511, 0.468` |
