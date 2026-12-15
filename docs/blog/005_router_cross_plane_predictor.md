# RouterCrossPlanePredictor: Multi-Mode Routing & Learned Gaussian Noise vs. SIGReg

## Why

In Physical AI scenes, predicting a single deterministic latent averages uncertainty when multiple plausible outcomes exist. We wanted each plane predictor to output `n = 4` candidate modes routed by `NoiseBestKRouter` whose highest probability matches the target embedding's similarity percentage—and to test whether learned Gaussian noise can replace SIGReg/VICReg to stop representation collapse.

## What

Implemented `NoiseBestKRouter`, `LearnedGaussianNoise`, and `RouterCrossPlanePredictor` (`n = 4` mode predictors per plane) with both `soft_kl` and `top1_mse` similarity alignment in `TriPlaneJepaModel`, and ran a 6-way ablation on `BouncingBalls3DDataset`.

**Findings:**
- **Router alignment worked:** `top1_mse` matched `prob_max = 0.995–0.999` to `sim_max = 1.000`.
- **Learned Gaussian noise (one-sided OR two-sided) did NOT prevent collapse:** Across all one-sided and two-sided `target_router_enabled=True` runs (with or without `LearnedGaussianNoise` `min_std=0.1`, `EMA=True` or `False`), batch `std` collapsed to `0.00027–0.00049` and Ridge $R^2$ remained `~0` (`-0.0166` to `-0.0548`). Full details and both tables are on the [project page blog](../../project-page/blog/005-router-cross-plane-predictor.html).
