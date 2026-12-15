# Variable 1-to-2 Plane Dropout & 1/2/3-Plane Predictor Context

## Why

To handle severe viewpoint/plane missingness, each per-plane predictor should accept **1, 2, or 3 surviving planes** dynamically while training drops **at least 1 and at most 2 planes** (`min_drop = 1, max_drop = 2, drop_prob = 1.0`).

## What

Updated `PlaneDropout` and `TriPlaneJepaModel` to physically exclude dropped planes from `cross_ctx`, so predictors dynamically receive 1, 2, or 3 planes while predicting all 3 target planes (`hw`, `dh`, `wd`).

**Measured findings (`100` steps on `BouncingBalls3DDataset`):**
- Training dropped `1` plane `51` times and `2` planes `49` times.
- Evaluation ran cleanly with 3 planes (`('hw', 'dh', 'wd')`), 2 planes (`('dh', 'wd')`, `('hw', 'wd')`), and 1 plane (`('hw',)`, `('wd',)`), achieving `loss_hw = 0.0000–0.0006` and `prob_max_hw = 0.998` vs. `sim_max_hw = 1.000` under `top1_mse`.
- Without an explicit variance regularizer, batch `std` still collapsed (`0.00036–0.00045`, Ridge $R^2 \approx 0$). Full table is on the [project page blog](../../project-page/blog/006-variable-plane-dropout.html).
