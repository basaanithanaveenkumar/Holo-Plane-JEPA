# Differentiable Signed Combination Matching ({-1, 0, +1}) + Per-Plane SIGReg

## Why

To match `K = 4` predicted candidate embeddings to `M = 4` target candidate embeddings via **1-to-1 alone (`+1`)**, **addition (`+1, +1`)**, and **subtraction (`+1, -1`)**, we implemented `DifferentiableSignedMatcher` (Gumbel-Softmax STE over `{-1, 0, +1}`) alongside per-plane `SigRegLoss`.

## Measured Findings (`100` Steps on `BouncingBalls3DDataset`)

- **Ternary `W` worked:** `W` actively used `-1`, `0`, and `+1` (`3–4` subtractions, `141–148` skips, `104–112` additions/1-to-1s per batch of `256` pairs), with `loss_emb = 0.1291–0.1463` and `loss_prob = 0.2201–0.2423`.
- **Collapse check:** `lr = 1e-3` collapsed `std` to `0.00031–0.00032`; `lr = 2e-4` slowed contraction to `std = 0.00538` (with Ridge $R^2 = -0.0075, -0.0432, -0.0493$). Full details on [project-page/blog/009-differentiable-signed-matcher.html](../../project-page/blog/009-differentiable-signed-matcher.html).
