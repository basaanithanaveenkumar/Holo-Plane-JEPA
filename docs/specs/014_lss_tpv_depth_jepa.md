# Spec 014 — Clean LSS-TPV Lifting & Depth-Distribution Matching JEPA (`exp/lss-tpv-depth`)

1. **What is it?**
   A clean Lift-Splat-Shoot (LSS) Tri-Perspective View JEPA architecture (`LssTpvViewLifter` + `LssTpvJepaModel`) starting directly from `VisionTransformer` camera encodings:
   - `LssTpvViewLifter` (`src/holo_plane_jepa/nn/lss_tpv_lifter.py`, registered in `VIEW_LIFTERS`) predicts categorical ray depth distributions `(B, N_cam, N_img, D_bins)` and context features, forms frustum outer products, and bilinearly/trilinearly splats features and orthogonal-axis depth distributions (`P^HW(z|x,y)`, `P^DH(x|y,z)`, `P^WD(y|x,z)`) onto all three TPV planes (`HW`, `DH`, `WD`).
   - `LssTpvJepaModel` (`src/holo_plane_jepa/models/lss_tpv_jepa_model.py`, registered in `MODELS`) predicts masked target plane latents AND orthogonal-axis depth distributions via three predictors (`HW`, `DH`, `WD`), matching predicted vs. target depth distributions via KL divergence alongside latent `SmoothL1` loss—without any anti-collapse regularizers (`SigRegLoss`, `ModeDiversityLoss`, `Clean InfoMax`).

2. **Who is it for?**
   Controlled evaluation of whether LSS-TPV uplifting + depth-distribution matching avoids representation collapse (`std`, Ridge $R^2$, `PlaneProbe R²`) and modal collapse (`top1`, `cand_cos`) across `HW`, `DH`, and `WD`.

3. **What is it not?**
   - Does not use cross-attention view lifting (`TpvViewLifter`), `SigRegLoss`, `ModeDiversityLoss`, `Clean InfoMax`, or `LayerFreezeSchedule`.
   - Does not touch `stable`, `main`, or `exp/layer-freeze-no-tricks`.

4. **What does done look like?**
   - Unit and integration tests in `tests/unit/test_lss_tpv.py` verify `LssTpvViewLifter` shapes, normalized depth probabilities (`sum == 1`), differentiability back to `VisionTransformer`, and `LssTpvJepaModel` forward/backward with both deterministic and router predictors.
   - `pytest -v` passes all tests cleanly.
   - Controlled benchmark on `BouncingBalls3DDataset` (`256` train / `64` val) compares:
     1) Deterministic 3-plane predictors (`EMA on` vs `EMA off`, `Muon` vs `AdamW`),
     2) Multi-mode `RouterCrossPlanePredictor` (`EMA on` vs `EMA off`),
     reporting per-plane depth distribution metrics (`KL`, `TV`, `expected depth MAE`, `pred/tgt depth entropy`), representation collapse (`std`, `Ridge R²`, `PlaneProbe R²`), and modal collapse (`top1`, `cand_cos`).
   - Results published in Post 016 (`project-page/` + `docs/blog/`) with verified links.

5. **What features must it have?**
   - Registered `LssTpvViewLifter` and `LssTpvJepaModel` (one class per file, shape-annotated `forward`).
   - Experiment YAML configs under `configs/experiments/lss_tpv_*.yaml`.
