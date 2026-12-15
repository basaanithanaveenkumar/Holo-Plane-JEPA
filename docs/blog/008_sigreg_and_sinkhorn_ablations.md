# Candidate-Mode Routing (No Sum), Per-Plane SIGReg & Sinkhorn-Knopp Ablations

## Why

Removed weighted mode blending so online and target `RouterCrossPlanePredictor`s keep raw `(B, 4, N_tgt, D)` candidate embeddings, and evaluated per-plane `SigRegLoss` ($\lambda = 0.1$), `SinkhornKnoppLoss`, and their combination on `BouncingBalls3DDataset`.

## Measured Findings (`100` Steps, `256` Train / `64` Val)

- **All `4/4` candidate modes stayed active** (`entropy = 0.999–1.000`) across all ablations — this unblended candidate-mode `RouterCrossPlanePredictor` architecture is kept.
- **Cross-scene collapse persisted (`std = 0.00024–0.00031`, Ridge $R^2 \approx 0$)** for `SIGReg` (`0.1`–`10.0`), `Sinkhorn`, and `SIGReg + Sinkhorn` — both `SigRegLoss` and `SinkhornKnoppLoss` were removed from `src/` after failing the collapse check:
  1. Near `0`, `SIGReg`'s characteristic-function derivative `-t * sin(p * t)` vanishes, failing to escape early Smooth L1 contraction.
  2. Flattening `(B * M * N_tgt, D)` lets Sinkhorn equipartition across the `M * N_tgt` mode-position slots even when `TpvViewLifter` collapses across batch `B`.
- Full table and details: [project-page/blog/008-sigreg-and-sinkhorn-ablations.html](../../project-page/blog/008-sigreg-and-sinkhorn-ablations.html).
