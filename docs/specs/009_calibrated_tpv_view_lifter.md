# Spec 009: Camera-Calibrated 3D-to-2D `TpvViewLifter` & Unclamped Output

## 1. What Is It?
An upgrade to `TpvViewLifter` (and `MultiHeadCrossAttention`) replacing blind global cross-attention with true TPVFormer-style camera-calibrated 3D-to-2D projection:
- 3D reference pillars per `(h, w)`, `(z, h)`, and `(w, z)` query projected into calibrated camera `(u, v)` coordinates.
- Bilinear `grid_sample` feature lifting + spatial attention bias (`attn_bias`) onto matching camera patches.
- Explicit 2D spatial coordinate embeddings for plane queries and camera patches.
- Removal of `self.out_norm` (`LayerNorm`) at the output of `TpvViewLifter` so variance regularizers (`SigRegLoss` / `VicRegLoss`) operate without norm clamping.
- Config tuning (`use_ema: true`, `ema_momentum: 0.99`, `jepa_lr: 2.0e-4`).

## 2. Who Is It For?
Researchers verifying that TPV-JEPA preserves 3D `(x, y, z)` geometry across `HW`, `DH`, and `WD` without collapse.

## 3. What Is It Not?
- Not a hard-coded lookup for one object count; generalizes to any multi-camera scene matching the calibrated extrinsics/focal length.

## 4. What Does Done Look Like?
- `pytest -v` passes all unit & integration tests, including `attn_bias` tests and geometric projection tests.
- On `BouncingBalls3DDataset`, `TpvViewLifter` preserves substantially higher `(x, y, z)` Ridge $R^2$ across `HW`, `DH`, and `WD`, and `PlaneCollapseEvaluator` measures `std` and $R^2$ with `use_ema=True` and `jepa_lr=2e-4`.
