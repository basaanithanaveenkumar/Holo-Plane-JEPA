# 013 — Controlled Test: Random Layer Freezing Without Collapse Tricks Slows Collapse, Does Not Stop It

## Why

In Post 012, random equal-step layer freezing (`2` active groups per `10`-step window, `use_ema = false`) kept `std = 0.040–0.057` and `4/4` active modes on branch `stable` alongside `SigRegLoss`, `ModeDiversityLoss`, Clean InfoMax, attention-contrast pooling, and calibrated 3D-to-2D `TpvViewLifter`. To isolate whether layer freezing *alone* prevents collapse, we created branch `exp/layer-freeze-no-tricks` from `stable`, left `stable` untouched, stripped back to the Post-007 architecture (`0` collapse tricks), and tested `LayerFreezeSchedule` cleanly via `configs/experiments/tpv_jepa_layer_freeze_no_tricks.yaml`.

## What

- Restored Post-007 baseline modules on `exp/layer-freeze-no-tricks`: blind `TpvViewLifter` with `out_norm`, plain `mean(dim=1)` `NoiseBestKRouter`, weighted-sum `RouterCrossPlanePredictor`, `use_ema = false`, `sigreg_weight = 0.0`, `mode_diversity_weight = 0.0`, `infomax_loss_weight = 0.0`, `matcher_mode = "pairwise"`, `target_router_enabled = false`.
- Tested `Control (no schedule)` vs. `LayerFreezeSchedule` (`global` & `per_component`, `matched` & `independent`, `lr = 1e-3` & `2e-4`, `200` & `600` steps).

**Headline Honest Outcome:**

- **Does NOT prevent representation collapse:** Under `lr = 1e-3`, `std` collapsed from `0.0401` down to `0.00043` (`200` steps) and `0.00024` (`600` steps) in `per_component + matched`, and `0.00446` (`200` steps) -> `0.00090` (`600` steps) in `global + matched`. Even at `lr = 2e-4` (`600` steps), `std` shrank `6.4x` to `0.00623` with `PlaneProbe R² < 0`.
- **Does NOT prevent modal collapse:** Eval `top1` remained **`1/4`** across every run on all three planes (`HW, DH, WD`).
- **Interpretation:** Freezing `21/23` layers reduces effective per-parameter update steps (~`4x–11x` fewer updates), slowing contraction proportionally without changing the collapsed fixed point. On `stable`, layer freezing helps *stabilize* `SigRegLoss`, `ModeDiversityLoss`, and Clean InfoMax rather than replacing them.

## Measured Table (`BouncingBalls3DDataset`, `256` Train / `64` Val, `0` Tricks)

| Run (`use_ema = false`) | Steps | `std` (`HW, DH, WD`) | Ridge `R²` | `PlaneProbe R²` | Eval `top1` / Entropy |
| --- | --- | --- | --- | --- | --- |
| Init Step 0 (Post-007) | `0` | `0.0401, 0.0401, 0.0402` | `0.263, 0.189, 0.303` | `0.037, -0.001, 0.022` | `1/4,1/4,1/4` \| `0.993,0.798,0.974` |
| Control (no schedule, `1e-3`) | `200` | `0.00031, 0.00031, 0.00031` | `0.043, 0.022, 0.018` | `-0.006, -0.023, -0.028` | `1/4,1/4,1/4` \| `0.999,0.997,0.997` |
| `per_comp + matched` (`1e-3`) | `200` | `0.00043, 0.00043, 0.00043` | `0.051, 0.023, 0.022` | `-0.006, -0.023, -0.028` | `1/4,1/4,1/4` \| `0.619,0.823,0.370` |
| `global + indep` (`1e-3`) | `200` | `0.00126, 0.00126, 0.00126` | `0.121, 0.110, 0.106` | `-0.006, -0.023, -0.027` | `1/4,1/4,1/4` \| `0.797,0.480,0.423` |
| `global + matched` (`1e-3`) | `200` | `0.00445, 0.00446, 0.00447` | `0.225, 0.132, 0.215` | `-0.004, -0.022, -0.027` | `1/4,1/4,1/4` \| `0.658,0.431,0.654` |
| `per_comp + matched` (`1e-3`) | `600` | `0.00024, 0.00024, 0.00024` | `0.027, 0.009, 0.011` | `-0.006, -0.023, -0.028` | `1/4,1/4,1/4` \| `0.652,0.749,0.370` |
| `global + matched` (`1e-3`) | `600` | `0.00090, 0.00090, 0.00090` | `0.100, 0.055, 0.092` | `-0.006, -0.023, -0.028` | `1/4,1/4,1/4` \| `0.444,0.604,0.489` |
| `global + matched` (`2e-4`) | `600` | `0.00623, 0.00623, 0.00623` | `0.174, 0.106, 0.170` | `-0.006, -0.023, -0.027` | `1/4,1/4,1/4` \| `0.866,0.767,0.662` |
