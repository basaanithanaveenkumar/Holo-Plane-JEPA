# Spec 013 — Default `MuonAdamWOptimizer`, Per-Parameter TensorBoard Logging & 10k-Step Retrigger

1. **What is it?**
   - `MuonAdamWOptimizer` (`src/holo_plane_jepa/training/muon_adamw_optimizer.py`): wraps `torch.optim.Muon` (`adjust_lr_fn="match_rms_adamw"`) for all 2D matrix weights and `torch.optim.AdamW` for all non-2D parameters (biases, norms, 3D queries/positional embeddings, 4D patch conv weights), wired as the default optimizer in `configs/base.yaml` and `PlaneCollapseEvaluator`.
   - `TensorBoardExperimentLogger` (`src/holo_plane_jepa/training/tensorboard_logger.py`): logs training losses, per-plane collapse/probe/mode-diversity scalars (`std`, `Ridge R²`, `PlaneProbe R²`, `top1`, `active_modes`, `entropy`, `cand_cos`), and every named parameter's tensor histogram, L2 norm, std, and gradient norm to TensorBoard event files.

2. **Who is it for?**
   `PlaneCollapseEvaluator` and long-horizon (`10,000`-step) collapse / optimization studies on `Holo-Plane-JEPA`.

3. **What is it not?**
   - Does not modify `stable` branch (`cbc9c71`).
   - Does not hardcode TensorBoard paths when `tensorboard.enabled` is false in fast unit tests.

4. **What does done look like?**
   - Unit tests in `tests/unit/test_muon_and_tensorboard.py` pass, verifying `MuonAdamWOptimizer` routing of 2D vs non-2D parameters, frozen-parameter tolerance (`grad=None`), invalid `optimizer` error handling, and `TensorBoardExperimentLogger` writing TensorBoard event files containing every named parameter.
   - Full `pytest -v` passes with `optimizer: muon` as default.
   - TensorBoard logs written for both the existing `200..2000` reference table (`lr = 2e-4` & `1e-3`) and newly triggered **`10,000`-step** Muon runs (`lr = 2e-4` & `1e-3`) with per-parameter histograms/scalars, summarized in Post 015.

5. **What features must it have?**
   - `MuonAdamWOptimizer` (one class per file) + `TensorBoardExperimentLogger` (one class per file).
   - `eval.optimizer` defaulting to `"muon"` in `configs/base.yaml` and `PlaneCollapseEvaluator`.
   - Configurable `eval.tensorboard` logging (`enabled`, `log_dir`, `param_log_every`).
