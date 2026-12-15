# Spec 001: Config System, Registries, From-Scratch ViT, and Minimal JEPA

## 1. What Is It?
A hierarchical YAML configuration system (`configs/` + `ConfigLoader`), an MMDetection-style component registry (`Registry` + `build_from_cfg`), a from-scratch Vision Transformer (ViT) image backbone under `src/holo_plane_jepa/nn/`, and a minimal `JepaModel` under `src/holo_plane_jepa/models/` to verify end-to-end JEPA masking, EMA target encoding, and latent prediction.

## 2. Who Is It For?
Researchers and engineers developing and testing 3D/4D Tri-Perspective View JEPA world models in `holo_plane_jepa`.

## 3. What Is It Not?
- **No dataset loaders or training loops yet:** `datasets/` and `training/` are out of scope for this milestone.
- **No tri-plane (`HW`, `DH`, `WD`) view lifting yet:** this milestone validates the 2D image backbone (`VisionTransformer`) and JEPA latent prediction mechanics first.
- **No external model libraries:** no `timm`, `transformers`, `mmengine`, or `hydra`; built purely with `torch`, `pyyaml`, and `loguru`.

## 4. What Does Done Look Like?
- Editable package installation of `holo_plane_jepa` succeeds inside `.venv`.
- `pytest tests/` passes all unit and integration tests for:
  1. `ConfigLoader` (`_base_` single/multi inheritance, deep merge overrides, missing/circular base errors).
  2. `Registry` & `build_from_cfg` (registration, duplicate/unknown error handling, instantiation).
  3. From-scratch ViT modules (`PatchEmbed`, `MultiHeadSelfAttention`, `FeedForward`, `TransformerBlock`, `VisionTransformer`) shapes, invalid input checks, and gradients.
  4. `JepaPredictor` and `JepaModel` (block masking, context/target encoding, EMA update, latent loss, and backward pass).
- A beginner-friendly blog post at `docs/blog/001_vit_and_jepa_from_scratch.md` following the `AGENTS.md` format with real measured outputs from running the code.

## 5. Features Included
- `configs/`: `base.yaml`, `models/vit_tiny.yaml`, `models/jepa_vit_tiny.yaml`, `experiments/jepa_smoke_test.yaml`.
- `src/holo_plane_jepa/config/`: `ConfigLoader` with recursive `_base_` resolution.
- `src/holo_plane_jepa/registries/`: `Registry` class, `BACKBONES`, `PREDICTORS`, `MODELS`, and `build_from_cfg`.
- `src/holo_plane_jepa/nn/`: one-class-per-file modules (`PatchEmbed`, `MultiHeadSelfAttention`, `FeedForward`, `TransformerBlock`, `VisionTransformer`, `JepaPredictor`) with shape comments on every line of `forward`.
- `src/holo_plane_jepa/models/`: `JepaModel` composing registered `nn` components with EMA target updates and masked latent MSE/Smooth-L1 loss.
