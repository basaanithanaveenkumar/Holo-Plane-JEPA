# Spec 011 — Random Layer-Wise Freezing & Target-Sync Schedule (`LayerFreezeSchedule`)

1. **What is it?**
   A reusable `LayerFreezeSchedule` (`src/holo_plane_jepa/training/layer_freeze_schedule.py`) that freezes all model layers except `active_layers` (default `2`) randomly sampled groups every `window_steps` (default `10`), rotating via a shuffled queue so every layer receives equal training windows in random order, and applies the same rotating freeze/update schedule across predictor and target branches (with EMA off, `use_ema: false`, as well as EMA on).

2. **Who is it for?**
   `PlaneCollapseEvaluator` and training pipelines evaluating whether stochastic layer freezing alters representation collapse or predictor modal collapse in `TriPlaneJepaModel`.

3. **What is it not?**
   - Does not alter model forward architecture (`VisionTransformer`, `TpvViewLifter`, `RouterCrossPlanePredictor`, `DifferentiableSignedMatcher`).
   - Does not change default training behavior when `layer_schedule` is omitted from config.

4. **What does done look like?**
   - Unit tests in `tests/unit/test_layer_freeze_schedule.py` verify:
     - Equal training step counts across all encoder, predictor, and target layer groups over full cycles (`max - min <= 1` window, exact equality over complete cycles).
     - Frozen layers have `requires_grad == False` and zero weight change during inactive windows, while active layers update.
     - Both `scope="per_component"` and `scope="global"` work cleanly, and invalid config raises `ValueError`.
     - Integration test in `PlaneCollapseEvaluator` with `layer_schedule` passes `pytest -v`.
   - Controlled 200-step benchmark on `BouncingBalls3DDataset` comparing:
     1. Baseline all-layer training (`use_ema=true`)
     2. `per_component` random layer freezing (`active_layers=2, window_steps=10`, `use_ema=false`, independent & matched target layer sync)
     3. `global` random layer freezing (`active_layers=2, window_steps=10`, `use_ema=false`, independent & matched target layer sync)
     4. Optional `per_component` with `use_ema=true` (`ema_momentum=0.99`)
     reporting representation collapse (`std`, Ridge $R^2$, `PlaneProbe R²`) and modal collapse (`cand_cos`, `online_top1`, `tgt_top1`, `W = -1`).

5. **What features must it have?**
   - One-class-per-file `LayerFreezeSchedule` in `src/holo_plane_jepa/training/layer_freeze_schedule.py`.
   - Supports `scope` in `("per_component", "global")` and `target_mode` in `("independent", "matched", "all")`.
   - Wired into `PlaneCollapseEvaluator` via optional `eval.layer_schedule` in YAML configs (`configs/experiments/tpv_jepa_layer_schedule_probe.yaml`).
