# Lifting Multi-Camera Views onto Tri-Planes: TPVFormer Lifting, Plane Dropout, and 3-Predictor Cross-Plane JEPA

## Why

A **Physical AI** agent — whether a household robot, warehouse manipulator, or autonomous vehicle — lives in a 3D physical world, not a flat 2D image. Understanding height, depth, and occlusion from multiple cameras is essential, yet storing a full dense 3D voxel grid scales cubically as $O(H \cdot W \cdot D)$. Even worse, if a model collapses all its predictions onto a single top-down Bird's-Eye View (BEV) plane ($HW$), it can ignore vertical structure ($DH$ and $WD$) and fail whenever height matters.

## What

We extended `holo_plane_jepa` from a 2D Vision Transformer (ViT) baseline to a full 3D **Tri-Perspective View (TPV) JEPA** world model (`TriPlaneJepaModel`) with five new capabilities:

1. **Readable, step-by-step Attention (`MultiHeadSelfAttention` & `MultiHeadCrossAttention`):** Refactored to separate `q_linear`, `key_linear`, `value_linear`, and `out_linear` projections with explicit `.unflatten`, `.transpose`, and `.flatten` shapes (plus optional `return_details=True` inspection).
2. **TPVFormer-Style View Lifting (`TpvViewLifter`):** Lifts multi-camera image tokens `(B, N_cam, N_img, D)` onto three orthogonal 2D planes: $HW$, $DH$, and $WD$.
3. **Plane Dropout (`PlaneDropout`):** Randomly replaces up to one entire plane with a learned drop token during training (`drop_prob=0.25`) so the model cannot lazily rely on BEV ($HW$) alone.
4. **Cross-Plane Masked Prediction with 3 Predictors:** Instead of matching a single pooled embedding, three dedicated predictors (`predictor_hw`, `predictor_dh`, `predictor_wd`) attend to surviving cross-plane context and predict masked latents for all three planes.
5. **Configurable Target Update (`use_ema: true | false`):** Supports momentum Exponential Moving Average (EMA) targets (`use_ema=True`) or direct weight synchronization (`use_ema=False`, `momentum=0.0`) for upcoming architecture comparisons (such as LeWorldModel-style setups).

**Headline measured result (CPU smoke test, `1,884,864` total parameters):** All `20` unit and integration tests pass in `2.47s`, and on a 20-step synthetic multi-camera run (`(2, 3, 3, 32, 32)`), Smooth L1 latent loss drops from `0.5259` to `0.0820` (`use_ema=True`, `0.471s`) and from `0.5259` to `0.2486` (`use_ema=False`, `0.422s`).

---

## 1. Tri-Perspective View (TPV) Lifting Explained from Scratch

Imagine looking at a car parked inside a room from three cameras (`Cam 1`, `Cam 2`, `Cam 3`). Instead of filling millions of tiny 3D cubes (voxels), TPV projects the scene onto **three orthogonal walls of a 3D box**:

- **$HW$ (Bird's-Eye View / Floor):** Tells you *where* objects sit left-right and front-back.
- **$DH$ (Side Wall):** Tells you *how tall* objects are along the depth axis.
- **$WD$ (Front Wall):** Tells you *how tall* objects are across the width axis.

![Multi-camera views lifted into a 3D Tri-Perspective View representation](../assets/tpv_triplane_lifting.jpg)

*What to notice:* Three camera views on the left pass through feature extraction and cross-attention lifting to populate three orthogonal 2D grids ($HW$, $DH$, $WD$) on the right. Instead of $H \times W \times D$ cells, we only store $HW + DH + WD$ tokens.

### Tiny Worked Example of `TpvViewLifter`

Using `configs/experiments/tpv_jepa_smoke_test.yaml`:
- Input batch: `2` scenes, `3` cameras each, `32 x 32` images (`patch_size = 8`) $\rightarrow$ `16` patches per camera, or `48` total camera memory tokens (`(2, 48, 96)`).
- Learnable plane queries:
  - $HW$ (`4 x 6`): `24` tokens (`(2, 24, 96)`)
  - $DH$ (`2 x 4`): `8` tokens (`(2, 8, 96)`)
  - $WD$ (`6 x 2`): `12` tokens (`(2, 12, 96)`)
- In each of the `2` lifting layers, all `44` tri-plane queries first attend to the `48` camera tokens (`MultiHeadCrossAttention`), then exchange 3D geometric context with one another (`MultiHeadSelfAttention`), and finally refine via a `FeedForward` MLP (Multi-Layer Perceptron).

---

## 2. Preventing Collapse with Plane Dropout & 3 Cross-Plane Predictors

When training on driving or robotics scenes, the ground plane ($HW$) is often the easiest shortcut. If the model only uses $HW$ to predict $HW$, the vertical planes ($DH$, $WD$) become useless.

Two mechanisms work together to prevent this collapse:

1. **Plane Dropout (`PlaneDropout`):** During training (`self.training == True`), with probability `0.25`, we drop **at most one** entire plane (weighted `(0.5, 0.25, 0.25)` so $HW$ is dropped most often) and replace its tokens with a learnable `dropped_token`. At least two planes always survive!
2. **Cross-Plane Masked Prediction with 3 Predictors:** Each plane still masks `50%` of its own spatial tokens (`target_hw`, `target_dh`, `target_wd`). All surviving context tokens from all three planes are tagged with a `plane_embed` (`0=HW, 1=DH, 2=WD`) and concatenated. Three separate predictors (`predictor_hw`, `predictor_dh`, `predictor_wd`) then reconstruct each plane's masked latents from the cross-plane context.

![Cross-plane masked prediction with PlaneDropout and 3 predictors](../assets/cross_plane_jepa_dropout.jpg)

*What to notice:* When $DH$ is dropped or masked (purple grid on the left), `Predictor DH` receives context arrows from the surviving $HW$ (cyan) and $WD$ (magenta) planes, forcing 3D geometric consistency across planes before matching the frozen EMA target embeddings on the right.

---

## 3. Crystal-Clear Attention Steps & Configurable EMA

To make every attention layer easy to trace and inspect, `MultiHeadSelfAttention` and `MultiHeadCrossAttention` avoid fused QKV matrices and instead compute `q`, `key`, `value`, attention `weights`, and `out` step by step. Passing `return_details=True` returns the full dictionary of intermediates for visualization or debugging.

Meanwhile, `TriPlaneJepaModel` exposes a `use_ema` boolean flag:
- `use_ema: true`: Target encoder weights update slowly via $\theta_{\text{tgt}} \leftarrow m\,\theta_{\text{tgt}} + (1 - m)\,\theta_{\text{ctx}}$ with $m = 0.996$.
- `use_ema: false`: `update_target_encoder()` uses $m = 0.0$ (direct weight sync), preparing a clean ablation switch for non-EMA world-model architectures.

---

## 4. Measured Checks & Honest Limits

All measurements below were collected directly on CPU in `.venv` (`torch 2.15.0`, `pytest 9.2.0`):

| Check | Measured Result | Notes |
| :--- | :--- | :--- |
| Full `pytest -v` suite (`20` tests) | `20 passed` in `2.47s` | Covers config loader, registries, attention details, `TpvViewLifter`, `PlaneDropout`, `CrossPlanePredictor`, and `TriPlaneJepaModel` |
| Model parameters (`tpv_jepa_smoke_test.yaml`) | Backbone `467,616` · Lifter `303,264` · Each predictor `114,336` (`x3`) · Target `770,880` (`1,884,864` total) | `ViT-Tiny` (`32x32`, `patch=8`) + `TpvViewLifter` (`4x6x2`) |
| 20-step smoke run (`use_ema=True`) | Total loss `0.5259` → `0.0820` (`HW: 0.0945`, `DH: 0.0870`, `WD: 0.0645`) in `0.471s` | Fixed random multi-camera tensor `(2, 3, 3, 32, 32)`, `AdamW lr=1e-3` |
| 20-step smoke run (`use_ema=False`, `m=0.0`) | Total loss `0.5259` → `0.2486` (`HW: 0.2388`, `DH: 0.2483`, `WD: 0.2588`) in `0.422s` | Moving targets every step keeps loss higher on short synthetic runs |

### Honest Limits & What Comes Next

- **Synthetic camera tensors only:** No real multi-camera Physical AI dataset (such as nuScenes, Occ3D, or robot manipulation videos) is loaded yet (`datasets/` and `training/` are next).
- **Random vs. geometric camera projection:** `TpvViewLifter` currently learns camera-to-plane cross-attention purely via learnable `cam_embed` and plane queries without explicit 3D reference-point projection (camera intrinsics/extrinsics deformable sampling). Adding camera geometry projection is a clear next improvement.
- **No downstream 3D occupancy probe yet:** Measuring true 3D representation quality (mIoU / occupancy accuracy) requires adding a downstream probe and real dataset loader.
