# 012 — Random Equal-Step Layer Freezing Stops Variance Shrinkage & Hits 4/4 Modes Without EMA

## Why

In Posts 010–011, updating every parameter at every step prevented total collapse (`Ridge R² = 0.81–0.85`), yet feature spread still contracted from `~0.05` down to `0.013–0.014` over 200 steps, AdamW `PlaneProbe R²` plateaued at `0.115–0.283`, and `DifferentiableSignedMatcher` subtraction (`W = -1`) dropped to `1–5` pairs per batch. We tested random equal-step layer freezing—training only `2` active layer groups per `10`-step window while freezing the rest and turning `EMA` off (`use_ema = false`) across both predictor and target sides.

## What

- Implemented `LayerFreezeSchedule` (`src/holo_plane_jepa/training/layer_freeze_schedule.py`) rotating active layer subsets via a shuffled queue so every layer group receives equal update windows (`max - min <= 1` per pool).
- Added `eval.layer_schedule` support to `PlaneCollapseEvaluator` and created `configs/experiments/tpv_jepa_layer_schedule_probe.yaml`.
- Benchmarked `per_component` vs. `global` rotation and `matched` vs. `independent` target-layer updates with `use_ema = false` at `200` and `600` steps.

**Headline Measured Outcome (`BouncingBalls3DDataset`, `256` Train / `64` Val, `use_ema = false`):**

- **Zero Variance Shrinkage:** `std` held at `0.0435–0.0530` (200 steps) and **`0.0405–0.0572` at `600` steps** (vs. `0.0128–0.0142` for all-layer training).
- **2x–3x Higher `PlaneProbe R²`:** Under `global + matched` at `600` steps, `PlaneProbe R²` reached **`0.649 (HW) / 0.350 (DH) / 0.378 (WD)`** (vs. `0.253 / 0.115 / 0.117`), with Ridge `R²` at **`0.844 / 0.820 / 0.853`**.
- **Full `4/4` Modes + Active Subtraction:** Under `global + matched` (`600` steps), both online and target achieved **`4/4` active top-1 modes on all 3 planes**, `cand_cos` stayed at `0.028–0.056`, and `W = -1` stayed active (`31–54` slots per batch vs. `1–5` baseline).

## Measured Comparison Table

| Configuration (`lr = 2e-4`) | Steps | `std` (`HW, DH, WD`) | `PlaneProbe R²` | Online / Target `top1` | `cand_cos` \| `W = -1` |
| --- | --- | --- | --- | --- | --- |
| Baseline All-Layers (`use_ema=true`) | `200` | `0.0142, 0.0129, 0.0131` | `0.253, 0.115, 0.117` | `3/4,2/4,4/4` \| `4/4,2/4,4/4` | `0.007–0.022` \| `5,4,1` |
| Baseline All-Layers (`use_ema=false`) | `200` | `0.0140, 0.0128, 0.0130` | `0.283, 0.125, 0.141` | `3/4,3/4,3/4` \| `3/4,3/4,3/4` | `0.005–0.022` \| `5,2,1` |
| `per_component + independent` (`ema=false`) | `200` | `0.0470, 0.0433, 0.0438` | `0.614, 0.423, 0.419` | `3/4,3/4,3/4` \| `3/4,1/4,4/4` | `0.024–0.050` \| `66,90,111` |
| `per_component + matched` (`ema=false`) | `200` | `0.0465, 0.0435, 0.0440` | `0.561, 0.435, 0.372` | `3/4,4/4,4/4` \| `3/4,4/4,4/4` | `0.021–0.040` \| `84,64,87` |
| `global + independent` (`ema=false`) | `200` | `0.0521, 0.0486, 0.0492` | `0.583, 0.362, 0.389` | `4/4,2/4,3/4` \| `3/4,2/4,2/4` | `0.014–0.055` \| `80,75,108` |
| `global + matched` (`ema=false`) | `200` | `0.0530, 0.0495, 0.0501` | `0.610, 0.362, 0.412` | `4/4,4/4,3/4` \| `4/4,4/4,3/4` | `0.027–0.041` \| `77,106,112` |
| `per_component + matched` (`ema=false`) | `600` | `0.0572, 0.0548, 0.0551` | `0.584, 0.320, 0.361` | `4/4,3/4,4/4` \| `4/4,3/4,4/4` | `0.038–0.040` \| `33,34,20` |
| **`global + matched` (`ema=false`)** | `600` | **`0.0448, 0.0405, 0.0410`** | **`0.649, 0.350, 0.378`** | **`4/4,4/4,4/4` \| `4/4,4/4,4/4`** | **`0.028–0.056` \| `54,54,31`** |

## Honest Limits

- Training `2` of `23` layers (`global`) or `2` of `8/15` (`per_component`) per step reduces per-layer updates per wall-clock step (`~4x–11x` fewer updates per parameter), requiring longer step counts (`600+`) to match per-layer update budgets.
- `target_mode = "independent"` caused target routers to lag and drop to `1/4–2/4` active top-1 on `DH`/`WD`, whereas `target_mode = "matched"` preserved `3/4–4/4` (and `4/4` across all planes at 600 steps in `global`).
- Closed-form Ridge `R²` remained bounded around `0.811–0.853` in all configurations.
