# 016 — Video Holo-JEPA: Combining BEVFormer Temporal Self-Attention with V-JEPA Future Prediction

## Why

A single-frame 3D world model sees *where* objects are, not *where they are going*. If a robotic arm is mid-reach toward a block or two objects are about to collide, a single snapshot cannot tell velocity from stillness — and predicting the future from one frozen frame forces the predictor to guess.

**BEVFormer** (Bird's-Eye View Transformer) solved this for autonomous driving by carrying a temporal memory: each frame's queries attend to the previous frame's BEV feature map before predicting. However, BEVFormer only maintains a single flat top-down plane (`HW`), which misses vertical motion and arm height.

## What

We extended **Holo-Plane-JEPA** into **Video Holo-JEPA (`VideoTriPlaneJepaModel`)** by combining:
1. **BEVFormer-Style Temporal TPV Self-Attention (`TpvTemporalSelfAttention`):** Recurrently fuses `H_{t-1}` and `Q_t` across all three orthogonal planes (`HW`, `DH`, `WD`) over `T_ctx` context frames.
2. **V-JEPA Spatiotemporal Masking + Sinkhorn Multi-Mode Prediction:** Tags context and future target tokens with `temporal_embed` (`SinkhornCrossPlanePredictor`) to predict `M = 4` candidate future TPV trajectories `(B, M, T_fut · N_p, D)` and per-token probabilities `(B, T_fut · N_p, M)` in one forward pass, matched against an Exponential Moving Average (EMA) target branch.

**Measured Smoke Check:** On a 10-step CPU smoke run (`configs/smoke/video_holo_jepa_smoke.yaml`, `BouncingBalls4DVideoDataset` with `T=4`, `context_frames=2`, `6×6×4` TPV grid, `MuonAdamWOptimizer`), training loss decreased from **`1.0661` → `1.0212`**, and all **70** unit + integration tests in `pytest tests/` pass.

---

## Architecture Diagram

![Video Holo-JEPA 4D Architecture](../assets/video_holo_jepa_architecture.jpg)

**What to notice:**
- **Left Panel (`TpvTemporalSelfAttention`):** Frames `t-2 -> t-1 -> t` are lifted onto `HW`, `DH`, and `WD`; each timestep attends to `[H_{t-1}; Q_t]` (concatenated previous history and current queries) before `PlaneDropout` masks 1–2 context planes.
- **Right Panel (`SinkhornCrossPlanePredictor`):** Surviving context tokens and future target queries `[T_ctx .. T-1]` are tagged with `(plane_embed, pos_embed, temporal_embed)` and routed via `SinkhornTokenRouter` so all `M` modes share equal `1/M` load across future TPV tokens.

---

## From BEVFormer TSA to 4D TPV-JEPA

### 1. How BEVFormer Uses Multiple BEV Features
In BEVFormer, **Temporal Self-Attention (TSA)** does not process each frame in isolation. Given the previous frame's BEV grid $H_{t-1}$ and current frame queries $Q_t$:
1. At $t = 0$ (no history), $H_{-1}$ is set to $Q_0$.
2. For $t \ge 1$, TSA concatenates $[H_{t-1}; Q_t]$ as keys and values and runs cross-attention from $Q_t$:
   $$\text{TSA}(Q_t, H_{t-1}) = \text{CrossAttn}\big(Q_t,\; [H_{t-1};\, Q_t]\big)$$
3. The updated feature $H_t$ carries motion cues across occlusion and feeds into $t + 1$.

### 2. Generalizing TSA to All Three Orthogonal Planes
In `TpvTemporalSelfAttention` (`src/holo_plane_jepa/nn/tpv_temporal_attention.py`), we instantiate one TSA block per plane (`temporal_attn_hw`, `temporal_attn_dh`, `temporal_attn_wd`) and unroll `forward_sequence` over `0 .. T_ctx - 1`. That way, `DH` and `WD` track vertical velocity (e.g., gripper Z-approach) just as `HW` tracks horizontal motion.

### 3. Spatiotemporal Future Prediction (V-JEPA Style)
After `PlaneDropout` drops 1–2 context planes, `VideoTriPlaneJepaModel` feeds surviving context tokens `(B, N_ctx_total, D)` with `(plane_id, pos_id, time_id)` into `SinkhornCrossPlanePredictor` to predict all `T_fut = T - T_ctx` future frames simultaneously, supervised against the EMA target encoder (`ema_momentum=0.99`, `stop-grad`) via `RelaxedWtaLoss`.

---

## Honest Limits & Next Steps
- **Synthetic 4D smoke test only:** Current numbers are from a 10-step CPU run on `BouncingBalls4DVideoDataset` (`32px`, `T=4`), verifying gradient flow, shapes, and loss decrease—not long-horizon robotics accuracy.
- **Next:** Extend `BaseHfRoboticsStreamingDataset` to yield multi-frame `(T, 3, 3, H, W)` clips from **DROID** and **BridgeData V2**, and measure GPU VRAM + throughput on `24×24×12` grids.
