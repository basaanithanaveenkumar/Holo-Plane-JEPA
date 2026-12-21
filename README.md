# Holo-Plane-JEPA (TPV-JEPA)

> Self-supervised 3D/4D Tri-Perspective View world model using Joint-Embedding Predictive Architectures for **Physical AI** (embodied robotics, autonomous driving, and 3D scene understanding).

> [!NOTE]
> **Status: Active Prototype** — Modular 12-registry package (`core/`, `nn/{layers,blocks,models}/`, `losses/{objectives,regularizers,composite}/`, `metrics/{quality,diagnostics,performance}/`, `data/`, `hub/`, `training/`, `evaluation/`, `visualization/`, `logging_utils/`, `cli/`), Pydantic `StrictModel` YAML config validation, from-scratch 3D/4D `TriPlaneJepaModel` & `VideoTriPlaneJepaModel`, `pytest` suite, project page (`docs/index.html`), and engineering blog posts are implemented.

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
├── configs/                               # Tiered YAML configs (smoke/, nano/, base/, master/, models/, datasets/, experiments/, logging/)
├── src/
│   └── holo_plane_jepa/
│       ├── core/                          # Registry (12 instances), build_from_cfg, ConfigLoader, Pydantic StrictModel schemas, ABCs
│       ├── nn/
│       │   ├── layers/                    # Attention, embeddings, feedforward, geometry, heads, regularization, routing
│       │   ├── blocks/                    # Encoders (TransformerBlock, ViT, TpvTemporalSelfAttention), lifters, predictors
│       │   └── models/                    # JepaModel, TriPlaneJepaModel, VideoTriPlaneJepaModel
│       ├── losses/
│       │   ├── objectives/                # SmoothL1LatentLoss, RelaxedWtaLoss, DifferentiableSignedMatcher, RouterAlignmentLoss
│       │   ├── regularizers/              # SigRegLoss, ModeDiversityLoss
│       │   └── composite/                 # TriPlaneJepaLoss
│       ├── metrics/
│       │   ├── quality/                   # PlaneProbeMetric
│       │   ├── diagnostics/               # RepresentationMetric
│       │   └── performance/               # ThroughputMetric
│       ├── data/                          # datasets/, preprocessing/, loaders/
│       ├── hub/                           # Hugging Face robotics streaming datasets (DROID, BridgeV2)
│       ├── training/                      # JepaTrainer, CheckpointManager, optimizers/, schedules/
│       ├── evaluation/                    # PlaneCollapseEvaluator
│       ├── visualization/                 # ImageCanvas, PcaVisualizer, AttentionVisualizer, TpvDiagnosticsVisualizer, TpvAffinityVisualizer
│       ├── logging_utils/                 # LoguruConfigurator, StdlibLogInterceptHandler, TensorBoardExperimentLogger
│       └── cli/                           # Thin entry points: train.py (holo-plane-jepa-train), evaluate.py (holo-plane-jepa-eval)
├── tests/                                 # Unit and integration tests (pytest)
├── docs/                                  # Project page, specs, refactor_map.md, assets, and blog
├── AGENTS.md                              # Always-on agent rules and engineering specification
└── README.md
```

### Data & Training Flow

```mermaid
flowchart LR
    ds["Datasets & Preprocessors<br/>(data/datasets, data/preprocessing, hub)"] --> ldr["Data Loaders<br/>(data/loaders)"]
    ldr --> mdl["Models<br/>(nn/models <- nn/blocks <- nn/layers)"]
    mdl --> loss["Losses<br/>(losses/{objectives,regularizers,composite})"]
    loss --> trn["Trainer, Optimizers, Schedules<br/>(training/)"]
    trn --> ev["Evaluator & Metrics<br/>(evaluation/, metrics/{quality,diagnostics,performance})"]
    ev --> vis["Visualizers & Logging<br/>(visualization/, logging_utils/)"]
```

### Quickstart (CLI)

```bash
uv run --no-sync holo-plane-jepa-train --config configs/smoke/tpv_jepa_smoke.yaml --steps 20 --log-dir runs/smoke
uv run --no-sync holo-plane-jepa-eval --config configs/smoke/tpv_jepa_smoke.yaml --checkpoint runs/smoke/last.pt
```

### How to Add a New Component

1. Create **one class per file** under the matching family subfolder (`nn/layers/`, `nn/blocks/`, `nn/models/`, `losses/{objectives,regularizers,composite}/`, `metrics/{quality,diagnostics,performance}/`, `data/`, `visualization/`, `training/{optimizers,schedules}/`).
2. Register the class with its canonical registry in `holo_plane_jepa.core.registries` (and inherit the matching ABC under `core/base/` for losses, metrics, datasets, processors, or visualizers):
   ```python
   from torch import Tensor, nn
   from holo_plane_jepa.core.registries import LAYERS


   @LAYERS.register()
   class MyCustomLayer(nn.Module):
       """Short docstring explaining purpose."""

       def forward(self, tokens: Tensor) -> Tensor:
           # Step 1: apply transformation.
           return tokens  # (B, N, D)
   ```
3. Export the class from its package `__init__.py` so registration runs on import.
4. Reference it in YAML via `{type: MyCustomLayer, ...}` — `build_from_cfg` handles instantiation automatically.

### Old → New Location Summary

Full file-by-file and class-by-class table: [docs/refactor_map.md](docs/refactor_map.md).

| Old Location (`main`) | New Location (`src/holo_plane_jepa/...`) |
|---|---|
| `registries/*` & `config/config_loader.py` | `core/{registry,registries,builder,config_loader}.py`, `core/schemas/*`, `core/base/*` |
| `nn/{attention,cross_attention,patch_embed,mlp,plane_dropout,learned_gaussian_noise,noise_best_k_router,sinkhorn_token_router,plane_probe}.py` | `nn/layers/<family>/*.py` (+ `nn/layers/geometry/triplane_pillar_projector.py`) |
| `nn/{transformer_block,vit,tpv_temporal_attention,tpv_lifter,*_predictor}.py` | `nn/blocks/<family>/*.py` |
| `models/*.py` | `nn/models/*.py` |
| `nn/{relaxed_wta_loss,differentiable_signed_matcher,sigreg_loss,mode_diversity_loss}.py` | `losses/{objectives,regularizers,composite}/*.py` |
| `datasets/*.py` | `data/{datasets,preprocessing,loaders}/*.py` & `hub/*.py` |
| `training/{muon_adamw_optimizer,layer_freeze_schedule}.py` | `training/{optimizers,schedules,trainer,checkpoint_manager}/*.py` |
| `training/plane_collapse_evaluator.py` | `evaluation/plane_collapse_evaluator.py` + `metrics/quality/plane_probe_metric.py` |
| `training/{representation_visualizer,tpv_diagnostics_visualizer}.py` | `visualization/*.py` + `metrics/diagnostics/representation_metric.py` |
| `training/tensorboard_logger.py` | `logging_utils/{tensorboard_logger,loguru_configurator,stdlib_log_intercept_handler}.py` |
| `training/cli.py` | `cli/{train,evaluate}.py` |

---

## Project Page, Blog & Guidelines

- Project page (static site & GitHub Pages source): [project-page/index.html](project-page/index.html) ([blog index](project-page/blog/index.html))
- Engineering blog markdown archive: [docs/blog/README.md](docs/blog/README.md)
- Always-on workspace rules: [AGENTS.md](AGENTS.md)
- Antigravity coding skill: [holo-plane-jepa-dev](.agents/skills/holo-plane-jepa-dev/SKILL.md)

---

## Topics

`physical-ai` · `jepa` · `tpvformer` · `tri-plane` · `3d-occupancy` · `world-model` · `robotics` · `autonomous-driving` · `self-supervised-learning` · `pytorch`

---

## License

TBD
