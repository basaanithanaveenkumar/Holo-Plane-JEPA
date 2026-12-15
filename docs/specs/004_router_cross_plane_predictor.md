# Spec 004: Router-Based Multi-Mode Cross-Plane Predictor

## 1. What Is It?
A multi-mode `RouterCrossPlanePredictor` (`NoiseBestKRouter` + `n` independent `CrossPlanePredictor` heads per plane, `n = 4`) and optional `LearnedGaussianNoise` on online embeddings, integrated into `TriPlaneJepaModel` to test (a) aligning the router's highest probability percentage with the target embedding's similarity score (`soft_kl` and `top1_mse`), and (b) whether learned Gaussian noise can replace SIGReg/VICReg to prevent representation collapse.

## 2. Who Is It For?
Researchers exploring multi-mode latent prediction and anti-collapse mechanisms in `holo_plane_jepa`.

## 3. What Is It Not?
- Not a Mixture-of-Experts sparse token-routing layer (it routes over `n` mode predictors per plane and aligns router probabilities with target similarity).
- Does not include VICReg/SIGReg — specifically tests learned Gaussian noise as an alternative.

## 4. What Does Done Look Like?
- `pytest -v` passes all `34` unit and integration tests after renaming to `RouterCrossPlanePredictor`.
- Measured 6-way ablation on `BouncingBalls3DDataset` reports `std`, `R²`, and router probability vs. target similarity alignment, documented on the project page blog (`project-page/blog/005-router-cross-plane-predictor.html`).
