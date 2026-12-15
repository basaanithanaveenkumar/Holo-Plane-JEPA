# 011 — Stopping Predictor Modal Collapse with `ModeDiversityLoss`, Attention-Contrast Pooling & Clean InfoMax

## Why

After Post 010 solved **encoder representation collapse** (`std = 0.0169–0.0184`, Ridge `R² = 0.81–0.85`), checking the router predictors exposed three symptoms of **modal (mode) collapse** across `HW`, `DH`, and `WD`:

1. **Candidate mode cloning:** Pairwise cosine similarity (`cand_cos`) across the 4 candidate heads rose from `~0.05` to `0.974–0.990`.
2. **Router `1/4` collapse:** Every validation scene selected the same top-1 mode (`1/4` active) at `eval()`.
3. **Vanishing subtraction:** `DifferentiableSignedMatcher` dropped `-1` assignments to `0` across all planes.

Root causes measured directly: (a) no orthogonality regularizer penalized candidate heads for cloning each other; (b) `context_tokens.mean(dim=1)` had `0.9990` cross-scene cosine similarity due to shared box background; and (c) router balance loss ran only on noisy logits, allowing Gaussian noise to mask `eval()` collapse.

## What

- **`ModeDiversityLoss`** (`src/holo_plane_jepa/nn/mode_diversity_loss.py`, registered in `LOSSES`): minimizes squared off-diagonal cosine similarity across the `M` candidate predictions per sample and across the batch.
- **Attention-contrast pooling** in `NoiseBestKRouter`: `(softmax(pool_linear(u)) - 1/N) · u` sums to zero over spatial weights, canceling shared scene background identically in `train()` and `eval()` without any `PlaneDropout` mismatch.
- **Clean InfoMax regularization** on noise-free `clean_probs = softmax(clean_logits)` alongside `align_weight = 0.1`, `infomax_loss_weight = 2.0`, `mode_diversity_weight = 1.0`.

**Measured Step-200 Outcome (`BouncingBalls3DDataset`, `256` Train / `64` Val):**

- `cand_cos` dropped from `0.990 / 0.974 / 0.983` to **`0.020 (HW) / 0.015 (DH) / 0.018 (WD)`**.
- Eval `online_top1` improved from `1/4` on all planes to **`3/4 (HW), 3/4 (DH), 4/4 (WD)`**, and `tgt_top1` to **`4/4 (HW), 3/4 (DH), 4/4 (WD)`**.
- `W = -1` stayed nonzero (`1 / 3 / 6`), `std` held at `0.01362–0.01500` (`> 2.7x` above the `0.005` collapse floor), and closed-form Ridge `R²` held at **`0.8435 (HW) / 0.8149 (DH) / 0.8462 (WD)`**.

## Measured Ablation Table (`200` Steps)

| Variant | `cand_cos` (`HW, DH, WD`) | Eval `online_top1` | Eval `tgt_top1` | `W = -1` | `std` / Ridge `R²` |
| --- | --- | --- | --- | --- | --- |
| Post 010 Baseline | `0.990, 0.974, 0.983` | `1/4, 1/4, 1/4` | `1/4, 1/4, 1/4` | `0, 0, 0` | `0.0174–0.0184` / `0.81–0.85` |
| + `ModeDiversityLoss` only | `0.018, 0.015, 0.023` | `1/4, 1/4, 1/4` | `1/4, 1/4, 3/4` | `3, 6, 2` | `0.0166–0.0184` / `0.81–0.85` |
| **+ Attention-Contrast + Clean InfoMax** | **`0.020, 0.015, 0.018`** | **`3/4, 3/4, 4/4`** | **`4/4, 3/4, 4/4`** | **`1, 3, 6`** | **`0.0136–0.0150` / `0.81–0.85`** |

## Honest Limits

- At step 200, `HW` online still has `3/4` top-1 active (`[0.420, 0.074, 0.127, 0.379]`, entropy `0.856`) while `DH` and `WD` reach `0.999–1.000`.
- Stronger router weights (`infomax_loss_weight = 2.0`, `balance_loss_weight = 1.0`) lowered `std` slightly (`0.0166–0.0184 -> 0.0136–0.0150`) and AdamW `PlaneProbe R²` (`0.3293 / 0.1819 / 0.1274`) while keeping Ridge `R²` unchanged (`0.8149–0.8462`).
