# 014 — Adding Calibrated 3D-to-2D Lifting + Layer Freezing Without Regularizers

## Why

In Post 013 (`exp/layer-freeze-no-tricks`, blind `TpvViewLifter`, zero regularizers), `LayerFreezeSchedule` still collapsed (`std = 0.00024–0.00623`, `Ridge R² = 0.01–0.22`). Here we added **only** the camera-calibrated 3D-to-2D `TpvViewLifter` back onto `exp/layer-freeze-no-tricks`—keeping `sigreg_weight = 0.0`, `mode_diversity_weight = 0.0`, `infomax_loss_weight = 0.0`, `use_ema = false`, and weighted-sum `RouterCrossPlanePredictor`—to measure what calibrated lifting + layer freezing accomplishes without regularizers.

## What

- Restored `src/holo_plane_jepa/nn/tpv_lifter.py` (3D-to-2D projection, `F.grid_sample`, spatial `attn_bias`, unclamped outputs) from `stable` onto `exp/layer-freeze-no-tricks`.
- Tested `Control (no schedule)` vs. `LayerFreezeSchedule` (`global` and `per_component`, `matched`, `lr = 1e-3` and `2e-4`, `200` and `600` steps).

**Headline Measured Outcome:**

- **Ridge `R²` locks at `0.829–0.867` across ALL runs:** Calibrated 3D-to-2D projection solves geometric alignment even without regularizers.
- **Amplitude shrinkage slows (but isn't stopped without `SigRegLoss`):** Under `lr = 1e-3`, `std` drops from `0.051–0.053` to `0.0049–0.0071` by 600 steps; under `lr = 2e-4`, `global + matched` preserves `std = 0.0237–0.0257`.
- **Probes & `4/4` routing still require the `stable` regularizers:** Without `SigRegLoss` + `ModeDiversityLoss` + Clean InfoMax, `PlaneProbe R²` falls to `-0.025 .. +0.043` (vs. `0.350–0.649` on `stable`) and eval `top1` stays at `1/4` (`lr = 1e-3`) or `2/4` (`lr = 2e-4`, `global + matched`) vs. `4/4` on `stable`.

## Measured Table (`BouncingBalls3DDataset`, `256` Train / `64` Val, `use_ema = false`)

| Variant (Calibrated Lifter, `0` Regularizers) | Steps | `std` (`HW, DH, WD`) | Ridge `R²` | `PlaneProbe R²` | Eval `top1` |
| --- | --- | --- | --- | --- | --- |
| Init Step 0 (Calibrated) | `0` | `0.0534, 0.0509, 0.0515` | `0.837, 0.816, 0.847` | `0.155, 0.112, 0.114` | `1/4, 1/4, 1/4` |
| Control (no schedule, `1e-3`) | `200` | `0.0055, 0.0047, 0.0050` | `0.854, 0.839, 0.867` | `-0.001, -0.017, -0.022` | `1/4, 1/4, 1/4` |
| Control (no schedule, `2e-4`) | `200` | `0.0178, 0.0163, 0.0167` | `0.837, 0.820, 0.857` | `0.004, -0.009, -0.018` | `1/4, 2/4, 2/4` |
| `global + matched` (`1e-3`) | `200` | `0.0081, 0.0072, 0.0074` | `0.854, 0.829, 0.863` | `-0.004, -0.015, -0.021` | `1/4, 1/4, 1/4` |
| `per_comp + matched` (`1e-3`) | `200` | `0.0076, 0.0066, 0.0069` | `0.847, 0.843, 0.856` | `0.003, -0.011, -0.018` | `1/4, 1/4, 1/4` |
| `global + matched` (`1e-3`) | `600` | `0.0071, 0.0063, 0.0065` | `0.857, 0.837, 0.864` | `0.003, -0.018, -0.025` | `1/4, 1/4, 1/4` |
| `per_comp + matched` (`1e-3`) | `600` | `0.0057, 0.0049, 0.0051` | `0.853, 0.836, 0.856` | `0.003, -0.016, -0.022` | `1/4, 1/4, 1/4` |
| **`global + matched` (`2e-4`)** | `600` | **`0.0257, 0.0237, 0.0242`** | **`0.833, 0.835, 0.857`** | `0.043, 0.014, 0.003` | `2/4, 2/4, 2/4` |
| `per_comp + matched` (`2e-4`) | `600` | `0.0212, 0.0194, 0.0199` | `0.832, 0.836, 0.855` | `0.017, -0.009, -0.014` | `1/4, 1/4, 3/4` |
| *Reference: Full `stable` (Post 012)* | `600` | *`0.0448, 0.0405, 0.0410`* | *`0.844, 0.820, 0.853`* | *`0.649, 0.350, 0.378`* | *`4/4, 4/4, 4/4`* |

## Long-Horizon Modal Collapse Check (`200 → 2,000` Steps, `global + matched`)

| LR | Step | `std` (`HW, DH, WD`) | Ridge `R²` | Eval `top1` | `cand_cos` (`HW, DH, WD`) |
| --- | --- | --- | --- | --- | --- |
| `2e-4` | `200` | `0.03837, 0.03593, 0.03658` | `0.832, 0.826, 0.853` | `1/4, 1/4, 1/4` | `-0.097, 0.020, 0.060` |
| `2e-4` | `600` | `0.02567, 0.02366, 0.02418` | `0.833, 0.835, 0.858` | `2/4, 2/4, 2/4` | `0.304, 0.338, 0.369` |
| `2e-4` | `1200` | `0.02173, 0.01978, 0.02029` | `0.839, 0.833, 0.860` | `3/4, 2/4, 2/4` | `0.563, 0.599, 0.581` |
| `2e-4` | `2000` | `0.02114, 0.01919, 0.01971` | `0.841, 0.834, 0.860` | `2/4, 2/4, 2/4` | **`0.629, 0.677, 0.654`** |
| `1e-3` | `200` | `0.00811, 0.00718, 0.00743` | `0.854, 0.829, 0.863` | `1/4, 1/4, 1/4` | `0.149, 0.224, 0.273` |
| `1e-3` | `600` | `0.00706, 0.00620, 0.00645` | `0.856, 0.836, 0.865` | `1/4, 1/4, 1/4` | `0.432, 0.513, 0.486` |
| `1e-3` | `1200` | `0.00649, 0.00568, 0.00592` | `0.853, 0.837, 0.864` | `1/4, 1/4, 2/4` | `0.439, 0.484, 0.442` |
| `1e-3` | `2000` | `0.00650, 0.00570, 0.00594` | `0.854, 0.835, 0.863` | `1/4, 2/4, 1/4` | `0.403, 0.215, 0.431` |
