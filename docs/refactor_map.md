# Holo-Plane-JEPA Refactor Map & Specification

> Branch: `refactor/ml-production-structure` (branched cleanly from `main` at `a10b0f2`)
> Package name preserved: `holo_plane_jepa` (`Holo-Plane-JEPA`)

---

## 1. Repository Detection & Data Flow

- **Framework:** PyTorch (`torch 2.15`, Python 3.12), YAML (`pyyaml`), Pydantic v2 (`StrictModel`), `loguru`, `tensorboard`, Hugging Face `datasets`.
- **Task Type:** Self-supervised 3D/4D Tri-Perspective View (TPV) Joint-Embedding Predictive Architecture (JEPA) world modeling for Physical AI.
- **Public Entry Points (preserved + extended):**
  - `holo-plane-jepa-train` → `holo_plane_jepa.cli.train:main` (preserving `--config`, `--steps`, `--log-dir`, plus `--resume`)
  - `holo-plane-jepa-eval` → `holo_plane_jepa.cli.evaluate:main`
- **Data & Execution Flow:**

```mermaid
flowchart LR
    ds["Datasets & Preprocessors<br/>(data/datasets, data/preprocessing, hub)"] --> ldr["Data Loaders<br/>(data/loaders)"]
    ldr --> mdl["Models<br/>(nn/models <- nn/blocks <- nn/layers)"]
    mdl --> loss["Losses<br/>(losses/{objectives,regularizers,composite})"]
    loss --> trn["Trainer, Optimizers, Schedules<br/>(training/)"]
    trn --> ev["Evaluator & Metrics<br/>(evaluation/, metrics/{quality,diagnostics,performance})"]
    ev --> vis["Visualizers & Logging<br/>(visualization/, logging_utils/)"]
```

---

## 2. Spec-Driven Development Answers

1. **What is it?**
   A strictly behaviour-preserving restructure of `holo_plane_jepa` into a production-grade, modular, registry-driven Python ML package (`core/`, `nn/{layers,blocks,models}`, `losses/{objectives,regularizers,composite}`, `metrics/{quality,diagnostics,performance}`, `data/`, `training/`, `evaluation/`, `visualization/`, `logging_utils/`, `cli/`, `hub/`), with Section 9.7 `loguru` + TensorBoard logging, Pydantic `StrictModel` config validation, `ruff` + `mypy` checks, and independent Test/Review agent verification.
2. **Who is it for?**
   Physical AI / world-model researchers and ML engineers training, probing, extending, and reproducing 3D/4D Holo-Plane-JEPA experiments with strict config validation, checkpoint compatibility, and clean module boundaries.
3. **What is it not?**
   - Not a repo or package rename (`holo_plane_jepa` and `holo-plane-jepa-*` stay intact).
   - Not a behavioural change, architecture redesign, or silent bugfix (all 4 pre-existing bugs on `main` are reported in Section 5 below and left untouched unless explicitly requested).
   - Not creating empty or unused packages (`dual_system/`, `simulation/`, `rl/`, `data/generation/`, `cli/generate_data.py` are omitted — data generation is reserved for additional GT only).
   - Not migrating all models to Section 9 config-driven node graphs yet (Section 9 starts only after Sections 1–8 pass, with a single-model prototype first).
   - Not pushing to `main` (all work stays on `refactor/ml-production-structure`).
4. **What does done look like?**
   - Every file in the old → new map below is moved via `git mv` or cleanly split/replaced, with no old copies or shims left behind.
   - `nn/`, `losses/`, and `metrics/` contain strictly their 3 specified subfolders plus `__init__.py`; every file has one class (<200 lines), every function <40 lines, numbered step-by-step `forward()` with shape comments on every tensor line, docstrings, and type hints.
   - Strict import boundaries enforced by tests (`nn/layers` ⊄ `nn/blocks`/`nn/models`; `nn/blocks` ⊄ `nn/models`; `nn`/`losses`/`metrics` ⊄ `training`/`evaluation`/`visualization`/`cli`; `data`/`hub` ⊄ `nn/models`/`training`).
   - All 12 canonical registries (`LAYERS`, `BLOCKS`, `MODELS`, `LOSSES`, `METRICS`, `DATASETS`, `LOADERS`, `PROCESSORS`, `GENERATORS` [reserved for additional GT], `VISUALIZERS`, `OPTIMIZERS`, `SCHEDULES`) defined and verified.
   - All existing YAML configs validate under Pydantic `StrictModel` and build cleanly; all existing registry keys (`VisionTransformer`, `TpvViewLifter`, `TriPlaneJepaModel`, etc.) and `state_dict` checkpoint keys load with `strict=True`.
   - Exact numerical parity (`max abs diff == 0.0` or documented float tolerance) against the pre-refactor `main` reference snapshot (`scratch/main_reference.pt`).
   - Section 9.7 logging verified by tests (`configs/logging/default.yaml`, `<ckpt_dir>/train.log`, `enqueue=True`, `diagnose=False`, rotation, stdlib `logging` interception, stable TensorBoard tags, `purge_step` resume, rank behavior, NaN/Inf reporting).
   - `pytest tests/`, `ruff check`, and `mypy src/` pass with zero errors, and the independent Review Agent reports zero open blocker or major findings.
   - `README.md` updated with folder tree, Mermaid data flow, how to add a component, and old → new map.
5. **What features must it have?**
   - 12-registry factory architecture (`core/registry.py`, `core/registries.py`, `core/builder.py`) and Pydantic `StrictModel` config schemas (`core/schemas/`).
   - Preserved synthetic & Hugging Face streaming datasets (`data/datasets/`, `hub/`), preprocessing (`data/preprocessing/`), and registered loaders (`data/loaders/`).
   - Centralized `logging_utils/` (`LoguruConfigurator`, `TensorBoardExperimentLogger`) configured once in `cli/` entry points.
   - Checkpointing + `--resume` support (`training/checkpoint_manager.py`).
   - Performance metrics (`metrics/performance/throughput_metric.py`) for `performance/samples_per_second` and `system/gpu_memory` TensorBoard tags.

---

## 3. Complete Old → New File & Class Map

### 3.1 `core/` (from `registries/` and `config/`)

| Old File (`main`) | Old Class / Symbols | New Path (`src/holo_plane_jepa/...`) | Action |
|---|---|---|---|
| `registries/registry.py` | `Registry` | `core/registry.py` | `git mv` + add `.register()` alias alongside `.register_module()` |
| `registries/instances.py` | `BACKBONES`, `DATASETS`, `VIEW_LIFTERS`, `PREDICTORS`, `LOSSES`, `MODELS` | `core/registries.py` | `git mv` + define all 12 registries (`LAYERS`, `BLOCKS`, `MODELS`, `LOSSES`, `METRICS`, `DATASETS`, `LOADERS`, `PROCESSORS`, `GENERATORS`, `VISUALIZERS`, `OPTIMIZERS`, `SCHEDULES`) |
| `registries/builder.py` | `build_from_cfg` | `core/builder.py` | `git mv` + kwargs forwarding + clear error messages |
| `config/config_loader.py` | `ConfigLoader` | `core/config_loader.py` | `git mv` + integrate `StrictModel` schema validation |
| *(new)* | `StrictModel`, `ExperimentConfig`, `LoggingConfig` | `core/schemas/strict_model.py`, `core/schemas/logging_config.py`, `core/schemas/experiment_config.py` | New validated Pydantic v2 config schemas |
| *(new)* | `BaseLoss`, `BaseMetric`, `BaseDataset`, `BaseProcessor`, `BaseVisualizer` | `core/base/base_loss.py`, `base_metric.py`, `base_dataset.py`, `base_processor.py`, `base_visualizer.py` | New ABC interfaces (one class per file) |
| `registries/__init__.py`, `config/__init__.py` | package exports | `core/__init__.py` | Replaced by `core/__init__.py`; remove empty `registries/`, `config/` |

### 3.2 `nn/` (strictly `layers/`, `blocks/`, `models/` + `__init__.py`)

| Old File (`main`) | Old Class | New Path (`src/holo_plane_jepa/...`) | Registry |
|---|---|---|---|
| `nn/attention.py` | `MultiHeadSelfAttention` | `nn/layers/attention/multi_head_self_attention.py` | `LAYERS` |
| `nn/cross_attention.py` | `MultiHeadCrossAttention` | `nn/layers/attention/multi_head_cross_attention.py` | `LAYERS` |
| `nn/patch_embed.py` | `PatchEmbed` | `nn/layers/embeddings/patch_embed.py` | `LAYERS` |
| `nn/mlp.py` | `FeedForward` | `nn/layers/feedforward/feed_forward.py` | `LAYERS` |
| `nn/plane_dropout.py` | `PlaneDropout` | `nn/layers/regularization/plane_dropout.py` | `LAYERS` |
| `nn/learned_gaussian_noise.py` | `LearnedGaussianNoise` | `nn/layers/regularization/learned_gaussian_noise.py` | `LAYERS` |
| `nn/noise_best_k_router.py` | `NoiseBestKRouter` | `nn/layers/routing/noise_best_k_router.py` | `LAYERS` |
| `nn/sinkhorn_token_router.py` | `SinkhornTokenRouter` | `nn/layers/routing/sinkhorn_token_router.py` | `LAYERS` |
| `nn/plane_probe.py` | `PlaneProbe` | `nn/layers/heads/plane_probe.py` | `LAYERS` |
| *(split from `nn/tpv_lifter.py`)* | `TriPlanePillarProjector` | `nn/layers/geometry/triplane_pillar_projector.py` | `LAYERS` |
| `nn/transformer_block.py` | `TransformerBlock` | `nn/blocks/encoders/transformer_block.py` | `BLOCKS` |
| `nn/vit.py` | `VisionTransformer` | `nn/blocks/encoders/vision_transformer.py` | `BLOCKS` |
| `nn/tpv_temporal_attention.py` | `TpvTemporalSelfAttention` | `nn/blocks/encoders/tpv_temporal_self_attention.py` | `BLOCKS` |
| `nn/tpv_lifter.py` (286L) | `TpvViewLifter` | `nn/blocks/lifters/tpv_view_lifter.py` | `BLOCKS` |
| `nn/jepa_predictor.py` | `JepaPredictor` | `nn/blocks/predictors/jepa_predictor.py` | `BLOCKS` |
| `nn/cross_plane_predictor.py` | `CrossPlanePredictor` | `nn/blocks/predictors/cross_plane_predictor.py` | `BLOCKS` |
| `nn/router_cross_plane_predictor.py` | `RouterCrossPlanePredictor` | `nn/blocks/predictors/router_cross_plane_predictor.py` | `BLOCKS` |
| `nn/sinkhorn_cross_plane_predictor.py` | `SinkhornCrossPlanePredictor` | `nn/blocks/predictors/sinkhorn_cross_plane_predictor.py` | `BLOCKS` |
| `models/jepa_model.py` | `JepaModel` | `nn/models/jepa_model.py` | `MODELS` |
| `models/tri_plane_jepa_model.py` (546L) | `TriPlaneJepaModel` | `nn/models/tri_plane_jepa_model.py` (split loss logic to `losses/`) | `MODELS` |
| `models/video_tri_plane_jepa_model.py` (224L) | `VideoTriPlaneJepaModel` | `nn/models/video_tri_plane_jepa_model.py` | `MODELS` |

*(Old `models/` directory removed after `git mv` into `nn/models/`.)*

### 3.3 `losses/` (strictly `objectives/`, `regularizers/`, `composite/` + `__init__.py`)

| Old File (`main`) | Old Class | New Path (`src/holo_plane_jepa/...`) | Registry |
|---|---|---|---|
| `nn/relaxed_wta_loss.py` | `RelaxedWtaLoss` | `losses/objectives/relaxed_wta_loss.py` | `LOSSES` |
| `nn/differentiable_signed_matcher.py` | `DifferentiableSignedMatcher` | `losses/objectives/differentiable_signed_matcher.py` | `LOSSES` |
| *(split from `models/tri_plane_jepa_model.py`)* | `RouterAlignmentLoss` | `losses/objectives/router_alignment_loss.py` | `LOSSES` |
| *(new)* | `SmoothL1LatentLoss` | `losses/objectives/smooth_l1_latent_loss.py` | `LOSSES` |
| `nn/sigreg_loss.py` | `SigRegLoss` | `losses/regularizers/sigreg_loss.py` | `LOSSES` |
| `nn/mode_diversity_loss.py` | `ModeDiversityLoss` | `losses/regularizers/mode_diversity_loss.py` | `LOSSES` |
| *(split from `models/tri_plane_jepa_model.py`)* | `TriPlaneJepaLoss` | `losses/composite/tri_plane_jepa_loss.py` | `LOSSES` |

### 3.4 `metrics/` (strictly `quality/`, `diagnostics/`, `performance/` + `__init__.py`)

| Old File (`main`) | Old Class | New Path (`src/holo_plane_jepa/...`) | Registry |
|---|---|---|---|
| *(split from `training/plane_collapse_evaluator.py`)* | `PlaneProbeMetric` | `metrics/quality/plane_probe_metric.py` | `METRICS` |
| *(split from `training/representation_visualizer.py` & `tpv_diagnostics_visualizer.py`)* | `RepresentationMetric` | `metrics/diagnostics/representation_metric.py` | `METRICS` |
| *(new — Section 9.7 tags)* | `ThroughputMetric` | `metrics/performance/throughput_metric.py` | `METRICS` |

### 3.5 `data/` & `hub/` (from `datasets/`)

| Old File (`main`) | Old Class | New Path (`src/holo_plane_jepa/...`) | Registry |
|---|---|---|---|
| `datasets/bouncing_balls_3d.py` | `BouncingBalls3DDataset` | `data/datasets/bouncing_balls_3d_dataset.py` | `DATASETS` |
| `datasets/bouncing_balls_4d_video.py` | `BouncingBalls4DVideoDataset` | `data/datasets/bouncing_balls_4d_video_dataset.py` | `DATASETS` |
| *(new)* | `ImagePreprocessor` | `data/preprocessing/image_preprocessor.py` | `PROCESSORS` |
| *(new)* | `TorchDataLoaderBuilder` | `data/loaders/torch_data_loader_builder.py` | `LOADERS` |
| `datasets/base_hf_robotics_stream.py` | `BaseHfRoboticsStreamingDataset` | `hub/hf_robotics_streaming_dataset.py` | *(base)* |
| `datasets/droid_streaming.py` | `DroidStreamingDataset` | `hub/droid_streaming_dataset.py` | `DATASETS` |
| `datasets/bridge_v2_streaming.py` | `BridgeV2StreamingDataset` | `hub/bridge_v2_streaming_dataset.py` | `DATASETS` |

*(Old `datasets/` directory removed after `git mv`.)*

### 3.6 `training/`, `evaluation/`, `visualization/`, `logging_utils/`, `cli/` (from `training/`)

| Old File (`main`) | Old Class / Functions | New Path (`src/holo_plane_jepa/...`) | Registry |
|---|---|---|---|
| `training/muon_adamw_optimizer.py` | `MuonAdamWOptimizer` | `training/optimizers/muon_adamw_optimizer.py` | `OPTIMIZERS` |
| *(new wrapper)* | `AdamWOptimizer` | `training/optimizers/adamw_optimizer.py` | `OPTIMIZERS` |
| `training/layer_freeze_schedule.py` (311L) | `LayerFreezeSchedule` | `training/schedules/layer_freeze_schedule.py` + `training/schedules/layer_group_inspector.py` | `SCHEDULES` |
| *(split from `training/plane_collapse_evaluator.py`)* | `JepaTrainer` | `training/trainer.py` | — |
| *(new — save/load/resume)* | `CheckpointManager` | `training/checkpoint_manager.py` | — |
| `training/plane_collapse_evaluator.py` (454L) | `PlaneCollapseEvaluator` | `evaluation/plane_collapse_evaluator.py` | — |
| `training/representation_visualizer.py` (438L) | `RepresentationVisualizer` | `visualization/image_canvas.py`, `visualization/pca_visualizer.py`, `visualization/attention_visualizer.py` | `VISUALIZERS` |
| `training/tpv_diagnostics_visualizer.py` (387L) | `TpvDiagnosticsVisualizer` | `visualization/tpv_diagnostics_visualizer.py` | `VISUALIZERS` |
| `training/tensorboard_logger.py` | `TensorBoardExperimentLogger` | `logging_utils/tensorboard_logger.py` | — |
| *(new — Section 9.7)* | `LoguruConfigurator`, `StdlibLogInterceptHandler` | `logging_utils/loguru_configurator.py`, `logging_utils/stdlib_log_intercept_handler.py` | — |
| `training/cli.py` | `parse_args`, `main` | `cli/train.py` (`holo-plane-jepa-train`) | — |
| *(new)* | `evaluate` CLI | `cli/evaluate.py` (`holo-plane-jepa-eval`) | — |

### 3.7 Logging Configs (Section 9.7)

| New Config Path | Purpose |
|---|---|
| `configs/logging/default.yaml` | Default loguru levels, file rotation, `enqueue=True`, `diagnose=False`, scalar/visual/param intervals |

---

## 4. Compatibility Guarantees (Section 8)

- **Registry Keys:** Every existing YAML `type:` (`VisionTransformer`, `TpvViewLifter`, `JepaPredictor`, `CrossPlanePredictor`, `RouterCrossPlanePredictor`, `SinkhornCrossPlanePredictor`, `JepaModel`, `TriPlaneJepaModel`, `VideoTriPlaneJepaModel`, `RelaxedWtaLoss`, `DifferentiableSignedMatcher`, `SigRegLoss`, `ModeDiversityLoss`, `BouncingBalls3DDataset`, `BouncingBalls4DVideoDataset`, `DroidStreamingDataset`, `BridgeV2StreamingDataset`) stays unchanged.
- **Checkpoint Keys:** Every `nn.Module` attribute name on `JepaModel`, `TriPlaneJepaModel`, `VideoTriPlaneJepaModel`, `TpvViewLifter`, and `VisionTransformer` stays identical so checkpoints saved on `main` load with `strict=True`.
- **Config Formats:** All existing YAML configs under `configs/` remain valid and loadable via `ConfigLoader().load(...)` with `StrictModel` validation.
- **Public Commands:** `holo-plane-jepa-train` continues to accept `--config`, `--steps`, `--log-dir`.

---

## 5. Pre-Existing Bugs Found on `main` (Reported Only — Not Silently Fixed)

Per Section 1 ("Report bugs, don't silently fix them"), the following 4 pre-existing bugs on `main` are preserved during the behaviour-preserving refactor and should be fixed only in a follow-up task after approval:

1. **`PlaneCollapseEvaluator` assumes 5D image inputs:** `training/plane_collapse_evaluator.py` unpacks `images` as `(B, N_cam, C, H, W)` and reads `train_ds.images` / 3D `coords`, so passing `VideoTriPlaneJepaModel` + `BouncingBalls4DVideoDataset` (6D `videos`, 4D `coords`) fails.
2. **`VideoTriPlaneJepaModel` ignores `similarity_align_mode`:** `models/video_tri_plane_jepa_model.py` accepts `similarity_align_mode` in `__init__` but ignores it in `forward()`, always computing `soft_kl` (`F.kl_div`) alignment.
3. **`PlaneDropout.dropped_token` is an unused trainable `nn.Parameter`:** `nn/plane_dropout.py:40` allocates `nn.Parameter(torch.zeros(1, 1, embed_dim))`, which is inserted into `updated[name]` for dropped planes that callers discard when building surviving context, leaving a zero-gradient parameter in optimizers.
4. **`TensorBoardExperimentLogger.log_embeddings` warns on repeated `(step, tag)`:** `training/tensorboard_logger.py:49` does not clear `<log_dir>/<step:05d>/<encoded_tag>` before `add_embedding`, printing `warning: Embedding dir exists`.

---

## 6. Step-by-Step Migration & Multi-Agent Plan (Sections 8, 10, 11)

1. **Reference Capture (Before any source edits):** Run a fixed-seed capture script on untouched `main` saving inputs, `state_dict`s, outputs, losses, and metrics for `JepaModel`, `TriPlaneJepaModel` (CrossPlane, Router, Sinkhorn), `VideoTriPlaneJepaModel`, `BouncingBalls3DDataset`, `BouncingBalls4DVideoDataset`, and `PlaneCollapseEvaluator` to `scratch/main_reference.pt`.
2. **Package-by-Package Migration Order:**
   - **Pkg 1 — `core/` + `logging_utils/` + `configs/logging/`**
   - **Pkg 2 — `nn/layers/`**
   - **Pkg 3 — `nn/blocks/`**
   - **Pkg 4 — `losses/`**
   - **Pkg 5 — `nn/models/`**
   - **Pkg 6 — `metrics/`**
   - **Pkg 7 — `data/` + `hub/`**
   - **Pkg 8 — `visualization/`**
   - **Pkg 9 — `training/` + `evaluation/` + `cli/` + `README.md`**
3. **Per-Package Verification Loop (Sections 10–11):**
   - Extract AST stubs of new/moved public interfaces (no bodies) + name map to `scratch/stubs/<pkg>/`.
   - **Independent Test Agent** (fresh session, `flash` model) writes unit/integration/regression tests (visible + held-out) from spec & stubs.
   - **Coding Agent** (current model) performs `git mv` + refactor, runs `pytest`, `ruff check`, `mypy`, and reference parity check, then commits the package on `refactor/ml-production-structure`.
   - **Independent Review Agent** (fresh session, `pro` model) audits diff, independently runs `pytest` / `ruff` / `mypy` / config builds / mutation check, and signs off (zero blocker/major findings).
4. **Section 9 Prototype Gate:** After Sections 1–8 + 9.7 pass end-to-end and receive Review Agent sign-off, prototype `JepaModel` as a Section 9 config-driven node graph, prove exact numerical match, and pause for approval before migrating the remaining models.
