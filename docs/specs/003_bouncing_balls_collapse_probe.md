# Spec 003: Synthetic 3D Bouncing Balls Dataset & Per-Plane Collapse Probe

## 1. What Is It?
A pure-PyTorch synthetic 3D multi-camera dataset (`BouncingBalls3DDataset`) rendering 2–3 colored 3D spheres inside a bounded 3D volume, paired with three independent linear plane probes (`PlaneProbe`) and an evaluator (`PlaneCollapseEvaluator`) that checks whether `TriPlaneJepaModel` suffers from vertical plane collapse ($T^{DH}, T^{WD}$ failing on $z$ while $T^{HW}$ succeeds on $x, y$).

## 2. Who Is It For?
Researchers and developers validating geometric fidelity and anti-collapse behavior in `holo_plane_jepa`.

## 3. What Is It Not?
- Not a physics engine or video dataset yet (frames are independent 3D configurations with known $(x, y, z)$, radii, and colors).
- Does not depend on external graphics libraries (no OpenGL, Blender, or `numpy`); uses vectorized analytic ray-sphere intersection in PyTorch.

## 4. What Does Done Look Like?
- `pytest -v` passes all new unit and integration tests for `BouncingBalls3DDataset`, `PlaneProbe`, and `PlaneCollapseEvaluator` alongside existing tests.
- Running the collapse diagnostic on `BouncingBalls3DDataset` trains `TriPlaneJepaModel` and probes:
  - $T^{HW} \to (x, y)$
  - $T^{DH} \to (y, z)$
  - $T^{WD} \to (x, z)$
  reporting real held-out validation MSE and $R^2$ for every plane, comparing `plane_drop_prob=0.0` vs. `plane_drop_prob=0.25`.
- Results and visual renders are documented in `docs/blog/003_bouncing_balls_plane_collapse.md`, `docs/index.html`, and `README.md`.

## 5. Features Included
- `DATASETS` registry (`src/holo_plane_jepa/registries/instances.py`).
- `BouncingBalls3DDataset` (`src/holo_plane_jepa/datasets/bouncing_balls_3d.py`): 3 calibrated pinhole cameras around `[-1, 1]^3`, depth-buffered Lambertian-shaded spheres with distinct fixed colors and ground-truth `(x, y, z)`, `radii`, `colors`.
- `PlaneProbe` (`src/holo_plane_jepa/nn/plane_probe.py`): `LayerNorm -> Flatten -> Linear` probe with shape-annotated `forward`.
- `PlaneCollapseEvaluator` (`src/holo_plane_jepa/training/plane_collapse_evaluator.py`): trains `TriPlaneJepaModel`, fits 3 independent frozen-feature probes, computes per-plane MSE and $R^2$, and flags asymmetric vertical collapse.
- `configs/datasets/bouncing_balls_3d.yaml` and `configs/experiments/tpv_jepa_collapse_probe.yaml`.
