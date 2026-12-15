# Anti-Mode-Cloning Alternatives to `ModeDiversityLoss` in `RouterCrossPlanePredictor`

In [`RouterCrossPlanePredictor`](../../src/holo_plane_jepa/nn/router_cross_plane_predictor.py), `M` `CrossPlanePredictor` heads share the same architecture and input context tokens. When trained densely against the same target (via `pairwise` `SmoothL1` or soft-blended routing), all `M` heads receive identical gradient pressure toward the conditional mean and clone into nearly parallel vectors (`cand_cos -> 0.63–0.99`).

Below is the complete design reference covering the **implemented** Relaxed Winner-Take-All (WTA) solution alongside the **remaining four** structural and loss-based alternatives.

```mermaid
flowchart TD
    ctx["Surviving Cross-Plane Context"] --> pred["RouterCrossPlanePredictor (M Heads)"]
    pred --> opt1["1. Relaxed-WTA Loss (Implemented: RelaxedWtaLoss)"]
    pred --> opt2["2. Hard Sparse Routing (top_k=1 STE / Gumbel)"]
    pred --> opt3["3. Asymmetric Inputs / Zero-Sum Residual Offsets"]
    pred --> opt4["4. Euclidean RBF / DPP Kernel Repulsion"]
    pred --> opt5["5. Online Cluster / Prototype Target Partitioning"]
```

---

## 1. Relaxed Winner-Take-All (WTA / Multiple Choice Learning) — *Implemented*

- **Module:** [`RelaxedWtaLoss`](../../src/holo_plane_jepa/nn/relaxed_wta_loss.py) (`matcher_mode: "wta"` in [`TriPlaneJepaModel`](../../src/holo_plane_jepa/models/tri_plane_jepa_model.py)).
- **Formulation:** Compute per-scene, per-mode error $L_{b,m} = \text{SmoothL1}(\text{pred}_{b,m}, \text{target}_b)$ across tokens and channels, then optimize:
  $$\mathcal{L}_{\text{WTA}} = (1 - \epsilon)\min_{m} L_{b,m} + \frac{\epsilon}{M}\sum_{m=1}^{M} L_{b,m}$$
- **Mechanism:** Every scene routes `(1 - ε + ε/M)` of its gradient solely into its best mode `best_idx`, while non-winning heads receive only `ε/M` (`0.0125` for `ε = 0.05, M = 4`) so heads never go completely dead while partitioning the dataset into mode-specialized subsets.

---

## 2. Hard Sparse Routing (`top_k = 1` Straight-Through Estimator)

- **Mechanism:** Instead of `top_k = 4` (dense gradients to all heads) or soft weighted sum, select strictly `1` active head per sample using `top_k = 1` with a Straight-Through Estimator (`hard=True`) or `gumbel_softmax(..., hard=True)` so prediction gradients flow only through the chosen mode `k*`.
- **Balance requirement:** Must be paired with an explicit marginal balance term (e.g., Switch `balance_loss` or `Clean InfoMax`) on clean logits so one lucky mode does not win `argmin`/`argmax` on 100% of scenes.
- **Tradeoff vs. WTA:** Routes based on *input context* before seeing prediction error, whereas WTA routes based on *posterior prediction error* (`argmin_m L_m`).

---

## 3. Asymmetric Conditioning & Zero-Sum Residual Offsets

Rather than running `M` symmetric copies of `CrossPlanePredictor` on identical tensors, break symmetry structurally:

1. **Per-Mode Conditioning / Noise Seeds:** Inject a distinct learned or orthogonal mode token `z_m` (`(1, 1, D_pred)`) or distinct MC-dropout / plane-dropout masks into each head `m` so identical weights cannot produce identical outputs.
2. **Base + Zero-Sum Residual Offsets:** Predict one shared conditional mean $\hat{e}_{\text{base}}$ and have the `M` mode heads output perturbations $\delta_1, \dots, \delta_M$ projected to zero-mean:
   $$\tilde{\delta}_m = \delta_m - \frac{1}{M}\sum_{j=1}^{M}\delta_j, \qquad \hat{e}_m = \hat{e}_{\text{base}} + \tilde{\delta}_m$$
   Because $\sum_m \tilde{\delta}_m = 0$, modes represent distinct deviations around the conditional mean rather than `M` copies of the mean itself.
3. **Heterogeneous Mode Architectures:** Vary depth, head count, or context window (e.g., short-range same-plane context vs. cross-plane global context) across the `M` predictors.

---

## 4. Euclidean RBF / Determinantal Point Process (DPP) Repulsion

Alternatives to cosine orthogonality (`ModeDiversityLoss`) when modes must differ in **magnitude** as well as direction:

1. **Gaussian RBF / Stein Repulsion:**
   $$\mathcal{L}_{\text{RBF}} = \frac{1}{M(M-1)}\sum_{i \neq j} \exp\left(-\frac{\|\hat{e}_i - \hat{e}_j\|_2^2}{2\sigma^2}\right)$$
   Repels predictions that get close in $L_2$ distance regardless of vector norm, avoiding scale-invariant collapse along a single ray.
2. **Determinantal Point Process (DPP) Volume Maximization:**
   $$\mathcal{L}_{\text{DPP}} = -\log \det(K + \eta I), \qquad K_{ij} = \text{sim}(\hat{e}_i, \hat{e}_j)$$
   Maximizes the joint volume spanned by all `M` candidates in embedding space rather than penalizing pairwise angles independently.

---

## 5. Online Target Clustering / Prototype Partitioning

- **Mechanism:** Maintain `M` running centroids (k-means / Sinkhorn-Knopp equipartition) over target plane representations across the batch and train head `m` primarily on targets assigned to cluster `m`.
- **Empirical Caveat (Post 008):** Equipartition across `(M * N_tgt)` slots can be satisfied even when batch variance collapses across scenes (`std -> 0.00031`), so cluster/prototype partitioning still requires an explicit encoder regularizer (such as `SigRegLoss`) or geometric anchor (`TpvViewLifter`) on the encoder outputs.
