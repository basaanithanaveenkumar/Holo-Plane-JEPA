# Holo-Plane-JEPA (TPV-JEPA) Engineering Blog

Per-topic writeups explaining each Physical AI milestone from first principles, with measured checks and honest limits.

1. [001 — Building a Config System, Vision Transformer, and Minimal JEPA from Scratch](./001_vit_and_jepa_from_scratch.md)
2. [002 — Lifting Multi-Camera Views onto Tri-Planes: TPVFormer Lifting, Plane Dropout, and 3-Predictor Cross-Plane JEPA](./002_triplane_tpv_jepa.md)
3. [003 — Probing Tri-Plane Collapse on Synthetic 3D Bouncing Balls in a Box](./003_bouncing_balls_plane_collapse.md)
4. [004 — Why Per-Plane, Batch-Wise Variance Regularization Is Needed in TPV-JEPA](./004_vicreg_per_plane_batch_stats.md)
5. [005 — RouterCrossPlanePredictor: Multi-Mode Routing & Learned Gaussian Noise vs. SIGReg](./005_router_cross_plane_predictor.md)
6. [006 — Variable 1-to-2 Plane Dropout & 1/2/3-Plane Predictor Context](./006_variable_plane_dropout.md)
7. [007 — Waking Up Dead Mode Predictors with Exploration Noise & Load-Balancing Bias](./007_router_load_balancing_wakeup.md)
8. [008 — Candidate-Mode Routing (No Sum), Per-Plane SIGReg & Sinkhorn-Knopp Ablations](./008_sigreg_and_sinkhorn_ablations.md)
9. [009 — Differentiable Signed Combination Matching ({-1, 0, +1}) + Per-Plane SIGReg](./009_differentiable_signed_matcher.md)
10. [010 — True TPVFormer-Style Calibrated 3D-to-2D Lifting & Unclamped Outputs Stop Collapse](./010_calibrated_tpv_lifter.md)
11. [011 — Stopping Predictor Modal Collapse with `ModeDiversityLoss`, Attention-Contrast Pooling & Clean InfoMax](./011_fixing_modal_collapse.md)
12. [012 — Random Equal-Step Layer Freezing Stops Variance Shrinkage & Hits 4/4 Modes Without EMA](./012_layer_freeze_schedule.md)
13. [013 — Controlled Test: Random Layer Freezing Without Collapse Tricks Slows Collapse, Does Not Stop It](./013_layer_freeze_no_tricks_control.md)
14. [014 — Adding Calibrated 3D-to-2D Lifting + Layer Freezing Without Regularizers](./014_calibrated_lifting_layer_freeze.md)
15. [015 — Default `MuonAdamWOptimizer`, Per-Parameter TensorBoard Telemetry & 10,000-Step Study](./015_muon_10k_tensorboard.md)
16. [016 — Video Holo-JEPA: Combining BEVFormer Temporal Self-Attention with V-JEPA Future Prediction](./016_video_holo_jepa_temporal_tpv.md)
