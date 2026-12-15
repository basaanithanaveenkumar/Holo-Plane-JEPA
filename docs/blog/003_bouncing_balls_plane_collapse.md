# Probing Tri-Plane Collapse on Synthetic 3D Bouncing Balls in a Box

## Why

A JEPA loss going down to `0.000` looks great on a training curve — until you realize the model might have cheated by outputting the **exact same constant vector for every scene** (total representation collapse), or by putting all 3D information into the top-down ground plane ($HW$) while ignoring the vertical planes ($DH$, $WD$) (asymmetric vertical collapse).

To catch both failure modes on CPU in seconds, we need a synthetic 3D benchmark where $(x, y, z)$ coordinates are exact and geometrically observable across multiple cameras.

## What

We built:
- **`BouncingBalls3DDataset`** (`src/holo_plane_jepa/datasets/bouncing_balls_3d.py`): Pure-PyTorch analytic ray-sphere renderer generating 3 calibrated pinhole views (top-oblique, side, front) of colored 3D spheres inside a bounded box with exact $(x, y, z)$ coordinates, radii, and colors.
- **`PlaneProbe`** (`src/holo_plane_jepa/nn/plane_probe.py`) & **`PlaneCollapseEvaluator`** (`src/holo_plane_jepa/training/plane_collapse_evaluator.py`): Trains `TriPlaneJepaModel` and fits three independent linear probes on frozen tri-plane embeddings:
  - $T^{HW} \to (x, y)$
  - $T^{DH} \to (y, z)$
  - $T^{WD} \to (x, z)$

**Headline finding:** Running the diagnostic exposed **severe total representation collapse** in the current unregularized `TriPlaneJepaModel` across both `use_ema=True` (`m=0.96`) and `use_ema=False` (`m=0.0`), with or without `PlaneDropout`: JEPA loss falls from `0.5307` to `0.0003–0.0034` in `80` steps, while feature batch standard deviation collapses **34x–260x** (`0.0393 → 0.00015–0.00114`) and held-out $R^2$ stays near `0` (`-0.026` to `-0.061`) on all three planes.

---

## 1. The Synthetic 3D Benchmark (`BouncingBalls3DDataset`)

Think of placing 2 or 3 brightly colored balls inside a dark 3D room and snapping three photos at once:
1. **Camera 0 (Top-Oblique):** Looks from above, clearly seeing $(x, y)$ floor positions.
2. **Camera 1 (Side):** Looks along the $x$-axis, clearly seeing $(y, z)$ height.
3. **Camera 2 (Front):** Looks along the $y$-axis, clearly seeing $(x, z)$ height.

![Three calibrated camera views of synthetic 3D spheres in a box](../assets/bouncing_balls_3cams.png)

*What to notice:* The actual `96x304` output rendered by `BouncingBalls3DDataset` (3 spheres: coral red, cyan blue, gold yellow). Notice how depth occlusion works in the rightmost view (cyan partially hides red), and how vertical position shifts cleanly between the top-oblique view (left) and the two side/front views (middle and right).

---

## 2. How Independent Plane Probing Exposes Collapse

After training `TriPlaneJepaModel`, we **freeze** the backbone and `TpvViewLifter` and train three separate linear probes (`LayerNorm -> Flatten -> Linear`):

- **Probe HW** tries to predict `(x_0, y_0, x_1, y_1)` from $T^{HW}$ alone.
- **Probe DH** tries to predict `(y_0, z_0, y_1, z_1)` from $T^{DH}$ alone.
- **Probe WD** tries to predict `(x_0, z_0, x_1, z_1)` from $T^{WD}$ alone.

We also measure the **batch standard deviation** (`std`) of each plane's embeddings across unseen validation scenes:
- If `std(HW)` is healthy and $R^2(HW)$ is high, while $R^2(DH)$ or $R^2(WD)$ drops near `0`, we have **asymmetric vertical plane collapse**.
- If `std` collapses near `0` on *all* planes, we have **total representation collapse** (constant trivial embedding).

---

## 3. Measured Collapse Results (`128` Train / `48` Val Scenes, `80` JEPA Steps)

All numbers below were measured on CPU (`configs/experiments/tpv_jepa_collapse_probe.yaml`):

| Configuration | JEPA Loss (`step 0 → 79`) | Batch `std` (`HW`, `DH`, `WD`) | Val $R^2$ (`HW`, `DH`, `WD`) | Collapse Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| Untrained (`0` steps) | `N/A` | `0.03932, 0.03934, 0.03937` | `-0.0348, -0.0121, -0.0113` | Healthy init variance; untrained features |
| `use_ema=True` (`m=0.96`), `Drop=0.00` | `0.5307 → 0.0003` | `0.00114, 0.00114, 0.00114` | `-0.0264, -0.0438, -0.0615` | **Total collapse** (`34x` std drop) |
| `use_ema=True` (`m=0.96`), `Drop=0.25` | `0.5307 → 0.0009` | `0.00044, 0.00044, 0.00044` | `-0.0263, -0.0437, -0.0614` | **Total collapse** (`89x` std drop) |
| `use_ema=False` (`m=0.0`), `Drop=0.00` | `0.5307 → 0.0020` | `0.00015, 0.00015, 0.00015` | `-0.0263, -0.0438, -0.0615` | **Total collapse** (`262x` std drop) |
| `use_ema=False` (`m=0.0`), `Drop=0.25` | `0.5307 → 0.0034` | `0.00018, 0.00018, 0.00018` | `-0.0263, -0.0438, -0.0615` | **Total collapse** (`218x` std drop) |

### Why Did This Happen? (Honest Root Cause Analysis)

1. **No Variance / Anti-Collapse Regularization:** `TriPlaneJepaModel` currently minimizes only `smooth_l1_loss(pred, target)` with no variance hinge or covariance/SIGReg penalty (unlike VICReg or LeWorldModel). As a result, driving all embeddings toward a single constant vector across scenes drives Smooth L1 loss to `~0.000`, fooling the optimizer.
2. **Why `PlaneDropout` Couldn't Prevent Total Collapse:** `PlaneDropout` prevents *asymmetric* reliance on one plane ($HW$) over vertical planes ($DH, WD$) **assuming representations don't collapse to a constant**. When the underlying JEPA objective lacks variance preservation, all three planes collapse together.
3. **Why Untrained $R^2$ Was Near Zero Too:** Linearly probing `2,304` (`24 x 96`) flattened random features on only `128` training scenes overfits the random projections unless the backbone actually learns localized spatial features.

### Next Step

Adding a configurable **LeWorldModel / VICReg-style variance + covariance (or SIGReg) anti-collapse loss** to `TriPlaneJepaModel` (so `std >= 1.0` across the batch) and re-running `PlaneCollapseEvaluator` will test both anti-collapse stability (`use_ema=False` vs `True`) and whether `PlaneDropout` protects vertical $R^2(DH)$ and $R^2(WD)$ once representations stay non-degenerate.
