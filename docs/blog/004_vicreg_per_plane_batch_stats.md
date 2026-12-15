# Why Per-Plane, Batch-Wise Variance Regularization Is Needed in TPV-JEPA

## Why

In a Joint-Embedding Predictive Architecture (JEPA), there is no pixel reconstruction loss tying representations back to RGB images. The predictor minimizes only latent prediction error (`smooth_l1_loss(pred, target)`). If both branches emit the exact same constant vector for every scene, prediction error reaches `0.000` while all `(x, y, z)` 3D geometry vanishes.

## What

We tested a VICReg-style variance + covariance regularizer on `TriPlaneJepaModel` following two rules:
1. **Regularize each plane independently:** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{smooth\_l1}}(\text{pred}, \text{target}) + \lambda_{\text{reg}} \big(\mathcal{R}(T^{HW}) + \mathcal{R}(T^{DH}) + \mathcal{R}(T^{WD})\big)$ so no single plane can collapse silently behind another.
2. **Compute statistics across the batch dimension `B`:** variance and covariance across `dim=0` prevent the encoder from outputting the same fixed spatial pattern for every scene.

**Measured result:** Batch-wise per-plane VICReg rescued feature variance ~500x (`std`: `0.0001–0.0011` $\to$ `0.5175–0.5910`), **but** held-out `(x, y, z)` Ridge $R^2$ stayed near `0` (`-0.0013` to `-0.0591`) because `TpvViewLifter`'s unprojected global cross-attention dropped `VisionTransformer`'s `0.8308` $R^2$ down to `0.04–0.16` even before training. Because it did not solve `(x, y, z)` recovery alone, we removed the temporary `VicRegLoss` patch and recorded the analysis here and on the [project page blog](../../project-page/blog/004-vicreg-per-plane-batch-stats.html).
