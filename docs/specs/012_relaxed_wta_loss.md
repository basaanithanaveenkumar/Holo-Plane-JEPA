# Spec 012 — Relaxed Winner-Take-All (WTA) Loss & Remaining Anti-Cloning Documentation

1. **What is it?**
   A `RelaxedWtaLoss` module (`src/holo_plane_jepa/nn/relaxed_wta_loss.py`, registered in `LOSSES`) implementing Multiple Choice Learning:
   $\mathcal{L}_{\text{WTA}} = (1 - \epsilon)\min_m L_m + \frac{\epsilon}{M}\sum_{m=1}^{M} L_m$,
   wired into `TriPlaneJepaModel` as `matcher_mode: "wta"`, plus architecture documentation covering the remaining anti-mode-cloning alternatives (`top_k=1` STE, asymmetric conditioning / residual offsets, RBF/DPP kernel repulsion, and prototype target clustering).

2. **Who is it for?**
   `TriPlaneJepaModel` runs with unblended `RouterCrossPlanePredictor` (`blend_modes: false`) testing whether scene-level competitive specialization prevents modal collapse (`cand_cos` cloning and `1/4` routing) over `2,000` training steps without `ModeDiversityLoss`.

3. **What is it not?**
   - Does not remove `ModeDiversityLoss` or `DifferentiableSignedMatcher`.
   - Does not modify `stable` branch (`cbc9c71`).

4. **What does done look like?**
   - Unit and integration tests in `tests/unit/test_wta_loss.py` pass, verifying exact `(1 - eps)*min + eps*mean` loss calculation, gradient routing ratios between winning and losing modes, invalid input checks, and `TriPlaneJepaModel(..., matcher_mode="wta")` backward pass.
   - `2,000`-step benchmark on `BouncingBalls3DDataset` (`configs/experiments/tpv_jepa_wta_long_probe.yaml`) reports `std`, Ridge $R^2$, `PlaneProbe R²`, `cand_cos`, `eval top1`, `act`, and `ent` at steps `200, 600, 1200, 2000`.
   - Remaining approaches documented under `docs/` and long-horizon results published in Post 015 with verified HTML links and full `pytest -v` pass.

5. **What features must it have?**
   - Registered `RelaxedWtaLoss` (one class per file, shape-annotated `forward`).
   - `matcher_mode: "wta"` and `wta_cfg` in `TriPlaneJepaModel`.
   - `configs/experiments/tpv_jepa_wta_long_probe.yaml`.
