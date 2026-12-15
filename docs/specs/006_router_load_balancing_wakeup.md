# Spec 006: Brief Exploration Noise & Load-Balancing Bias for RouterCrossPlanePredictor

## 1. What Is It?
An enhancement to `NoiseBestKRouter` and `RouterCrossPlanePredictor` adding:
- **Load-balancing bias** (`balance_bias_strength * (1/M - ema_usage)`) to router logits during training so underused/dead mode predictors receive positive logit pressure and wake up.
- **Brief exploration noise** (`exploration_noise_scale` decaying over `exploration_steps`) so all `n = 4` modes get sampled early in training.
- **Switch-style load-balancing loss** (`balance_loss = M * sum(f * P)`) alongside `router_entropy` and `active_modes` diagnostics.

## 2. Who Is It For?
Researchers preventing single-mode monopolization ("dead mode predictors") in `RouterCrossPlanePredictor`.

## 3. What Is It Not?
- Not a Mixture-of-Experts sparse token layer; continues to route over `n` mode predictors per plane.

## 4. What Does Done Look Like?
- `pytest -v` passes unit & integration tests verifying `ema_usage` updates, load-balancing bias boosts dead modes, `balance_loss` and `router_entropy` are finite, and `TriPlaneJepaModel` wakes up dead modes (`active_modes > 1`) compared to unbalanced `top1_mse`.
- Measured results (before vs. after load-balancing + exploration noise) and a new Nano Banana diagram are published on `project-page/blog/007-router-load-balancing-wakeup.html`.
