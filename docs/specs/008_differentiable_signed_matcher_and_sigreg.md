# Spec 008: Differentiable Signed Combination Matcher & Per-Plane SIGReg

## 1. What Is It?
A `DifferentiableSignedMatcher` module using ternary Gumbel-Softmax STE over `{-1, 0, +1}` to match `K` online candidate embeddings `(E_pred, p_pred)` to `M` target candidate embeddings `(E_targ, p_targ)` via addition (`+1, +1`), subtraction (`+1, -1`), or 1-to-1/alone (`+1, 0`), paired with per-plane `SigRegLoss` on `(T^{HW}, T^{DH}, T^{WD})`.

## 2. Who Is It For?
Researchers modeling compositional multi-modal latent predictions under uncertainty in `holo_plane_jepa`.

## 3. What Is It Not?
- Not a weighted probability average over modes (`W` has discrete `{-1, 0, +1}` values in the forward pass).

## 4. What Does Done Look Like?
- `pytest -v` passes all unit & integration tests for `DifferentiableSignedMatcher`, `SigRegLoss`, and `TriPlaneJepaModel` (`signed` matcher mode + per-plane SIGReg).
- Measured diagnostics on `BouncingBalls3DDataset` report `loss_emb`, `loss_prob`, `loss_sigreg`, ternary `W` distribution (`-1`, `0`, `+1`), batch `std`, and Ridge `R²`, documented with a Nano Banana diagram on `project-page/blog/009-differentiable-signed-matcher.html`.
