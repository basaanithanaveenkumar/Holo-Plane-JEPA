# Holo-Plane-JEPA (TPV-JEPA)

> Self-supervised 3D/4D Tri-Perspective View world model using Joint-Embedding Predictive Architectures for **Physical AI** (embodied robotics, autonomous driving, and 3D scene understanding).

> [!NOTE]
> **Status: Active Prototype** — Config inheritance (`configs/`, `ConfigLoader`), component registries (`BACKBONES`, `VIEW_LIFTERS`, `PREDICTORS`, `MODELS`), from-scratch `VisionTransformer`, `TpvViewLifter`, `PlaneDropout`, 3-predictor `TriPlaneJepaModel` (with configurable EMA), `pytest` suite, project page (`docs/index.html`), and engineering blog posts are implemented. Real multi-camera Physical AI `datasets/` and `training/` pipelines are planned next.

---

## Overview

**TPV-JEPA** bridges Tri-Perspective View (TPV) 3D scene representations with Joint-Embedding Predictive Architectures (JEPA) for self-supervised 3D/4D representation learning from multi-camera Physical AI video streams. By lifting multi-view images onto three orthogonal planes ($HW, DH, WD$) and predicting masked spatial or cross-plane latents directly in tri-plane embedding space, TPV-JEPA avoids both the cubic $O(HWD)$ cost of dense voxel grids and the pixel-level rendering overhead of generative occupancy world models.

![Holo-Plane-JEPA High-Level Architecture](docs/assets/holo_plane_jepa_high_level.jpg)

---

## Key Concepts

- **Tri-Perspective View ($HW, DH, WD$):** Decomposes 3D physical space into three orthogonal 2D feature planes (bird's-eye view $HW$ plus two vertical elevation planes $DH$ and $WD$), reducing complexity from $O(HWD)$ to $O(HW + DH + WD)$.
- **TPVFormer-Style View Lifting (`TpvViewLifter`):** Uses camera-tagged cross-attention and cross-plane self-attention to lift multi-camera tokens onto `HW`, `DH`, and `WD`.
- **Plane Dropout (`PlaneDropout`):** Randomly drops at most one entire context plane during training (weighted toward `HW`) so the model cannot collapse onto BEV features alone.
- **Cross-Plane Masked Prediction & 3 Predictors:** Uses three dedicated predictors (`predictor_hw`, `predictor_dh`, `predictor_wd`) attending to surviving cross-plane context to reconstruct and match all three target plane embeddings.
- **Configurable Target Strategy (`use_ema`):** Supports frozen EMA target updates (`use_ema: true`) or direct weight sync (`use_ema: false`, `momentum=0.0`) for non-EMA world-model comparisons.

---

## Architecture Overview

![Holo-Plane-JEPA Detailed Implementation Architecture](docs/assets/holo_plane_jepa_detailed_architecture.jpg)

```mermaid
flowchart LR
    cams["Multi-Camera Physical AI Views (B, N_cam, C, H, W)"] --> backbone["VisionTransformer Backbone"]
    backbone --> lift["TpvViewLifter (HW, DH, WD)"]
    lift --> drop["PlaneDropout (Drop <= 1 Plane in Train)"]
    drop --> mask["Cross-Plane Context + Masked Targets"]

    mask -->|"Cross-Plane Context"| p_hw["Predictor HW"]
    mask -->|"Cross-Plane Context"| p_dh["Predictor DH"]
    mask -->|"Cross-Plane Context"| p_wd["Predictor WD"]

    cams -->|"Target Branch (EMA / Sync)"| tgt["Target Backbone + Lifter"]

    p_hw -->|"Pred HW vs Target HW"| loss["Tri-Plane Smooth L1 Loss"]
    p_dh -->|"Pred DH vs Target DH"| loss
    p_wd -->|"Pred WD vs Target WD"| loss
    tgt --> loss
```

---

## Repository Structure

```text
Holo-Plane-JEPA/
├── src/
│   └── holo_plane_jepa/
│       ├── config/             # Recursive _base_ YAML ConfigLoader
│       ├── registries/         # MMDetection-style Registry & build_from_cfg
│       ├── nn/                 # PatchEmbed, Attention, CrossAttention, TpvViewLifter, PlaneDropout, PlaneProbe, ViT, Predictors
│       ├── models/             # JepaModel & TriPlaneJepaModel (3 predictors + configurable EMA)
│       ├── datasets/           # BouncingBalls3DDataset (synthetic 3-cam 3D scenes for collapse probing)
│       └── training/           # PlaneCollapseEvaluator (3-plane linear probing & collapse diagnostics)
├── configs/                    # Base, model, and experiment YAML configs with _base_ inheritance
├── tests/                      # Unit and integration tests (pytest)
├── docs/                       # Project page (index.html), specs (docs/specs/), assets, and blog (docs/blog/)
├── AGENTS.md                   # Always-on agent rules and engineering specification
├── .agents/
│   └── skills/
│       └── holo-plane-jepa-dev/
│           └── SKILL.md        # Antigravity coding workflow and verification checklist
└── README.md
```

---

## Project Page, Blog & Guidelines

- Project page (static site & GitHub Pages source): [project-page/index.html](project-page/index.html) ([blog index](project-page/blog/index.html))
- Engineering blog markdown archive: [docs/blog/README.md](docs/blog/README.md)
- Always-on workspace rules: [AGENTS.md](AGENTS.md)
- Antigravity coding skill: [holo-plane-jepa-dev](.agents/skills/holo-plane-jepa-dev/SKILL.md)

---

## References

- **SADL (Encoder Supply And Demand Loss, `sadl_weight: 0.0` by default):** Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao Zhang, Hao Zhao, and Guofeng Zhang. *SADL: On the Demand-Supply Geometry of Representation Collapse*. [arXiv:2611.21596](https://arxiv.org/abs/2611.21596), 2026. ([code](https://github.com/zju3dv/SADL))
- **LeJEPA / SIGReg (`sigreg_weight: 0.0` by default):** Randall Balestriero, Yann LeCun, et al. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*. [arXiv:2511.08544](https://arxiv.org/abs/2511.08544), 2025.

---

## Topics

`physical-ai` · `jepa` · `tpvformer` · `tri-plane` · `3d-occupancy` · `world-model` · `robotics` · `autonomous-driving` · `self-supervised-learning` · `pytorch`

---

## License

TBD
