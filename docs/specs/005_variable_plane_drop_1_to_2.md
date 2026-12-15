# Spec 005: Variable 1-to-2 Plane Dropout & 1/2/3-Plane Predictor Input

## 1. What Is It?
An upgrade to `PlaneDropout` and `TriPlaneJepaModel` so that:
- During training, **at least 1 and at most 2 planes are dropped** (`min_drop = 1, max_drop = 2, drop_prob = 1.0`).
- Dropped planes are **physically excluded** from the assembled cross-plane context, so each per-plane predictor (`CrossPlanePredictor` or `RouterCrossPlanePredictor`) accepts **1 plane, 2 planes, or all 3 planes** dynamically while still predicting all 3 target plane embeddings (`hw`, `dh`, `wd`).

## 2. Who Is It For?
Researchers testing cross-plane reconstruction robustness under severe multi-plane missing-view uncertainty in `holo_plane_jepa`.

## 3. What Is It Not?
- Not a change to `BouncingBalls3DDataset` or external dataset pipelines.

## 4. What Does Done Look Like?
- `pytest -v` passes unit & integration tests verifying:
  - `PlaneDropout(min_drop=1, max_drop=2, drop_prob=1.0)` always drops `1` or `2` planes in `train()` (never `0`, never `3`) and `0` in `eval()`.
  - `CrossPlanePredictor` and `RouterCrossPlanePredictor` run cleanly on 1-plane, 2-plane, and 3-plane context inputs.
  - `TriPlaneJepaModel` trains with 1–2 dropped planes and evaluates cleanly under 3-plane (0 dropped), 2-plane (1 dropped), and 1-plane (2 dropped) conditions.
- Measured uncertainty & collapse probe results are documented on `project-page/blog/006-variable-plane-dropout.html` and `docs/blog/006_variable_plane_dropout.md`.
