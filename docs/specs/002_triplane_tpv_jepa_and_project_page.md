# Spec 002: Physical AI Tri-Plane JEPA (`TpvViewLifter`, `PlaneDropout`, 3 Predictors, Configurable EMA)

## 1. What Is It?
An end-to-end 3D Tri-Perspective View (TPV) JEPA architecture for Physical AI, featuring:
- Clean, step-by-step `MultiHeadSelfAttention` and `MultiHeadCrossAttention` (separate `q_linear`, `key_linear`, `value_linear`, `out_linear` with `.unflatten`/`.transpose`/`.flatten` and optional `return_details=False`).
- From-scratch `TpvViewLifter` lifting multi-camera image tokens onto three orthogonal planes (`HW`, `DH`, `WD`).
- `PlaneDropout` to prevent BEV (`HW`) collapse by dropping at most one context plane during training.
- Cross-plane masked prediction with **three dedicated predictors** (`predictor_hw`, `predictor_dh`, `predictor_wd`) matching all three target plane embeddings.
- Configurable EMA (`use_ema: bool`) supporting momentum EMA updates (`true`) or direct weight sync (`false`, `momentum=0.0`).
- Physical AI framing across repository docs, plus an HTML project page (`docs/index.html`), Nano Banana visuals (`docs/assets/`), and per-topic blog posts (`docs/blog/`).

## 2. Who Is It For?
Physical AI researchers and engineers building self-supervised 3D/4D world models for robotics, embodied agents, and autonomous vehicles.

## 3. What Is It Not?
- Not a real driving/robotics dataset loader (`datasets/`) or full multi-epoch distributed training loop (`training/`).
- Not dependent on external repos (`HALO-Lift`, `HALE-WAM`) or pretrained weights (`timm`, `transformers`).

## 4. What Does Done Look Like?
- All unit and integration tests in `tests/` pass (`pytest -v`), including:
  - `MultiHeadSelfAttention` and `MultiHeadCrossAttention` shape checks and `return_details=True` dict outputs.
  - `TpvViewLifter` lifting `(B, N_cam, C, H_img, W_img)` -> `{"hw": (B, H*W, D), "dh": (B, Z*H, D), "wd": (B, W*Z, D)}`.
  - `PlaneDropout` dropping at most 1 plane during `train()` and 0 planes during `eval()`.
  - `CrossPlanePredictor` predicting masked latents for a target plane using cross-plane context from all surviving planes.
  - `TriPlaneJepaModel` running end-to-end from `configs/experiments/tpv_jepa_smoke_test.yaml`, verifying 3 per-plane losses, backward gradients through all 3 predictors + context lifter + backbone, frozen target branch, and both `use_ema=True` and `use_ema=False` target updates.
- `docs/index.html` project page, Nano Banana images in `docs/assets/`, and `docs/blog/` post covering all new concepts with real measured CPU numbers.

## 5. Features Included
- `VIEW_LIFTERS` registry (`src/holo_plane_jepa/registries/instances.py`).
- `src/holo_plane_jepa/nn/`: `attention.py` (refactored), `cross_attention.py`, `tpv_lifter.py`, `plane_dropout.py`, `cross_plane_predictor.py`.
- `src/holo_plane_jepa/models/`: `tri_plane_jepa_model.py`.
- `configs/models/tpv_jepa_tiny.yaml` and `configs/experiments/tpv_jepa_smoke_test.yaml`.
- Physical AI updates to `README.md`, `AGENTS.md`, `SKILL.md`, `pyproject.toml`, `docs/index.html`, and `docs/blog/002_triplane_tpv_jepa.md`.
