# Waking Up Dead Mode Predictors with Exploration Noise & Load-Balancing Bias

## Why

With `N = 4` mode predictors per plane in `RouterCrossPlanePredictor`, one mode can monopolize routing (`0.998`) and starve the other `3` predictors.

## What

Added usage-based load-balancing bias (`balance_bias_strength * (1/N - ema_usage)`), brief decaying exploration noise (`exploration_noise_scale`, `exploration_steps`), and Switch-style `balance_loss` to `NoiseBestKRouter` and `TriPlaneJepaModel`.

**Measured findings (`100` steps on `BouncingBalls3DDataset`):**
- Under `soft_kl`, active modes increased from `2/4` (`entropy = 0.583`) to `3/4` (`entropy = 0.812`, `probs = [0.297, 0.325, 0.372, 0.006]`).
- Under `top1_mse`, `CrossEntropy + MSE(max_p, 1.0)` overpowered `0.25 * balance_loss`, staying at `1/4` (`0.998`).
- Representation collapse across scenes persisted (`std = 0.00036–0.00045`, Ridge $R^2 \approx 0$). Full details and Nano Banana diagram on the [project page blog](../../project-page/blog/007-router-load-balancing-wakeup.html).
