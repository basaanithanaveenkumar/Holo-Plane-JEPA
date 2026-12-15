# Spec 010 — Fixing Predictor Modal Collapse (`ModeDiversityLoss` + InfoMax Normalized Router)

1. **What is it?**
   A two-part anti-modal-collapse upgrade for `RouterCrossPlanePredictor`, `NoiseBestKRouter`, and `TriPlaneJepaModel`:
   - `ModeDiversityLoss` (`src/holo_plane_jepa/nn/mode_diversity_loss.py`, registered in `LOSSES`), penalizing squared off-diagonal cosine similarity across the `M` candidate mode embeddings `(B, M, N_tgt, D)` so candidate heads cannot clone into one direction (`cand_cos -> 0.99`).
   - Normalized pooling (`F.layer_norm`) + InfoMax balance objective (`E[H(p(m|x))] - H(E[p(m|x)])`) in `NoiseBestKRouter`, combined with sparser `top_k: 2` routing so individual scenes select specialized modes (`active_top1 >= 3/4`) instead of collapsing to `1/4` top-1 with flat `~0.25` softmax weights.

2. **Who is it for?**
   Self-supervised Physical AI tri-plane world-model training using `TriPlaneJepaModel` with two-sided `RouterCrossPlanePredictor` and `DifferentiableSignedMatcher`.

3. **What is it not?**
   - Does not alter camera-calibrated `TpvViewLifter`, `VisionTransformer`, `JepaModel`, or `SigRegLoss`.
   - Does not force `top_k = 1` hard switching when `top_k = 2` is needed for two-candidate addition/subtraction in `DifferentiableSignedMatcher`.

4. **What does done look like?**
   - `pytest -v` passes all unit and integration tests (including new `ModeDiversityLoss` and `NoiseBestKRouter` checks).
   - Over `200` training steps on `BouncingBalls3DDataset` (`tpv_jepa_router_collapse_probe.yaml`):
     - Representation collapse stays fixed (`feat_std > 0.005`, `PlaneCollapseEvaluator` flags `False`, Ridge $R^2 > 0.75$ across `HW, DH, WD`).
     - Predictor modal collapse is eliminated: `eval()` `online_top1` and `tgt_top1` reach `>= 3/4` (target `4/4`), pairwise candidate cosine similarity `cand_cos` stays `< 0.35` (vs. `0.974–0.990`), and `DifferentiableSignedMatcher` keeps active `-1 / 0 / +1` signs.

5. **What features must it have?**
   - One-class-per-file `ModeDiversityLoss` in `src/holo_plane_jepa/nn/mode_diversity_loss.py` with inline tensor shapes in `forward` and `LOSSES` registry registration.
   - Normalized scene pooling and InfoMax balance loss in `NoiseBestKRouter` (`src/holo_plane_jepa/nn/noise_best_k_router.py`), exposing `balance_loss` and `active_top1` diagnostics if helpful while remaining backward compatible with existing `router` return keys.
   - `mode_diversity_weight` and `mode_diversity_cfg` wired in `TriPlaneJepaModel` and configured in `configs/models/tpv_jepa_router_tiny.yaml`.
