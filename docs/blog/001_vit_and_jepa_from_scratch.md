# Building a Config System, Vision Transformer, and Minimal JEPA from Scratch

## Why

Before lifting multi-camera driving images onto three orthogonal 3D planes ($HW, DH, WD$), we need two trustworthy foundations:

1. **A clean experiment configuration system** so model sizes and experiments can inherit shared defaults instead of copying YAML files.
2. **An image backbone and latent predictor built from scratch** with explicit tensor shapes on every line, so we know every dimension and gradient path works before adding 3D geometry.

Relying on opaque, pre-packaged model wrappers hides where shapes change and makes tri-plane extensions harder to debug later.

## What

We built four foundational pieces under `configs/` and `src/holo_plane_jepa/`:

- A recursive `_base_` YAML configuration loader (`ConfigLoader`) and MMDetection-style component registries (`BACKBONES`, `PREDICTORS`, `MODELS`).
- A from-scratch Vision Transformer (`VisionTransformer`) composed of one-class-per-file building blocks (`PatchEmbed`, `MultiHeadSelfAttention`, `FeedForward`, `TransformerBlock`).
- A lightweight Transformer predictor (`JepaPredictor`) and a Joint-Embedding Predictive Architecture wrapper (`JepaModel`) with Exponential Moving Average (EMA) target updates.
- **Headline result:** All `14` unit and integration tests pass in `4.24s` on CPU, and a `1.06M`-parameter `JepaModel` (`472,224` context encoder + `116,704` predictor + `472,224` frozen EMA target encoder) decreases synthetic Smooth L1 latent loss from `0.5216` (step 0) to `0.3835` (step 19) in `0.257s` over 20 AdamW steps.

---

## 1. The Big Idea in Plain Words

Think of solving a jigsaw puzzle with half the pieces hidden under sticky notes.

- A **generative pixel model** tries to paint every missing pixel back onto the hidden pieces. That wastes effort predicting fine textures (like exact asphalt grain or leaf edges).
- A **Joint-Embedding Predictive Architecture (JEPA)** does something simpler: it converts the *visible* pieces into compact meaning vectors (called **latents**) and asks a small **predictor** network to guess the *latents* of the hidden pieces.

![ViT and JEPA latent prediction flow](./assets/vit_jepa_flow.svg)

*What to notice in the figure above:* Only the visible blue context patches enter the **Context Encoder** (`32` of `64` patches), keeping its sequence length short. Gradients flow back through the **JEPA Predictor** and **Context Encoder**, while the **Target Encoder** receives **no gradients** and is updated slowly via an **Exponential Moving Average (EMA)**.

---

## 2. Tiny Worked Example: Turning an Image into Tokens

Suppose we feed a batch of `B = 2` small RGB images of shape `(2, 3, 64, 64)` into `VisionTransformer` (`patch_size = 8`, `embed_dim = 96`):

1. **Patchification (`PatchEmbed`):** A `2D` convolution with kernel size `8` and stride `8` slices each `64 x 64` image into an `8 x 8` grid of patches. That gives $N = 8 \times 8 = 64$ patch tokens, each represented as a `96`-dimensional vector: `(2, 3, 64, 64) -> (2, 64, 96)`.
2. **Positional Embeddings:** We add a learnable vector to each of the `64` slots so the Transformer knows *where* each patch sits in the image.
3. **Mask Split (`50%` mask ratio):** For each image in the batch, `JepaModel` shuffles the `64` patch indices and splits them into `32` visible **context indices** and `32` hidden **target indices**.
4. **Context vs. Target Encoding:**
   - The **Context Encoder** gathers only the `32` visible patches (`(2, 32, 96)`) and runs `4` `TransformerBlock` layers.
   - The **Target Encoder** (frozen EMA copy, `torch.no_grad()`) runs all `64` patches (`(2, 64, 96)`), applies `LayerNorm`, and gathers the `32` target vectors (`(2, 32, 96)`).
5. **Latent Prediction (`JepaPredictor`):** Projects context tokens from `96` down to a narrower `64`-dimensional bottleneck (`predictor_dim = 64`), appends `32` learnable mask tokens tagged with target positional embeddings, runs `2` Transformer blocks, and projects back to `96` dimensions (`(2, 32, 96)`).
6. **Loss:** Smooth L1 loss compares predicted target latents `(2, 32, 96)` directly against target encoder latents `(2, 32, 96)`.

### Inside Each Transformer Block

Every `TransformerBlock` uses **Pre-Norm** residual connections (normalize *before* each sublayer, which stabilizes gradient flow):

```mermaid
flowchart LR
    x["Input Tokens (B, N, D)"] --> ln1["LayerNorm"]
    ln1 --> mhsa["MultiHeadSelfAttention (4 heads, d_h = 24)"]
    mhsa --> add1["+ Residual"]
    x --> add1
    add1 --> ln2["LayerNorm"]
    ln2 --> mlp["FeedForward (Linear -> GELU -> Linear)"]
    mlp --> add2["+ Residual"]
    add1 --> add2
    add2 --> out["Output Tokens (B, N, D)"]
```

*What to notice:* Both sublayers preserve the exact `(B, N, D)` tensor shape (`(2, 32, 96)` in the context encoder, `(2, 64, 96)` in the target encoder), so blocks can be stacked to any depth without changing tensor dimensions. Here **GELU** stands for Gaussian Error Linear Unit, and **MLP** stands for Multi-Layer Perceptron.

---

## 3. Config Inheritance and Registries

Instead of hardcoding hyperparameters in Python scripts, `configs/experiments/jepa_smoke_test.yaml` composes two parent files using `_base_`:

```yaml
_base_:
  - ../base.yaml
  - ../models/jepa_vit_tiny.yaml
```

`ConfigLoader` recursively resolves `_base_` relative to each file, rejects circular inheritance, and deep-merges child keys over base dictionaries. Then `build_from_cfg(cfg["model"], MODELS)` looks up `"JepaModel"` in the `MODELS` registry, which in turn resolves `"VisionTransformer"` from `BACKBONES` and `"JepaPredictor"` from `PREDICTORS`.

---

## 4. Measured Checks & Honest Limits

All numbers below were measured directly on CPU in this repository's `.venv` (`torch 2.15.0`, `pytest 9.2.0`):

| Check | Measured Result | Scope / Baseline Note |
| :--- | :--- | :--- |
| Full `pytest` suite (`14` tests) | `14 passed` in `4.24s` | Unit tests (`ConfigLoader`, `Registry`, `ViT` blocks) + end-to-end integration test |
| Parameter breakdown (`jepa_smoke_test.yaml`) | Context `472,224` · Predictor `116,704` · Target `472,224` (`1,061,152` total) | `ViT-Tiny` (`64x64`, `patch=8`, `dim=96`, `depth=4`) |
| 20-step AdamW synthetic smoke run (`lr=1e-3`) | Loss `0.5216` (step 0) → `0.3835` (step 19) in `0.257s` | Measured on fixed `torch.randn(2, 3, 64, 64)` noise; no real dataset yet |

### What Is Still Open (Honest Limits)

- **Synthetic data only:** The `0.5216 -> 0.3835` loss drop only verifies that gradients, masking, and EMA updates work mechanically on random tensors. It does **not** demonstrate learned visual representations on real driving images.
- **Random patch masking vs. block masking:** `JepaModel` currently samples random independent patch indices; spatial block masking (which prevents trivial interpolation from adjacent pixels) is not added yet.
- **2D only so far:** Multi-camera surround-view datasets (`datasets/`), training loops (`training/`), and 3D tri-plane lifting (`HW, DH, WD`) are next milestones and are not implemented yet.
