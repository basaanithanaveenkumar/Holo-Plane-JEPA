from pathlib import Path

import pytest
import torch

from holo_plane_jepa.data.datasets.bouncing_balls_3d_dataset import BouncingBalls3DDataset
from holo_plane_jepa.nn.layers.heads.plane_probe import PlaneProbe


def test_bouncing_balls_dataset_shapes_ranges_and_determinism() -> None:
    """BouncingBalls3DDataset renders deterministic 3-camera RGB scenes and 3D labels."""
    ds_a = BouncingBalls3DDataset(num_samples=6, num_objects=2, img_size=32, seed=123)
    ds_b = BouncingBalls3DDataset(num_samples=6, num_objects=2, img_size=32, seed=123)

    assert len(ds_a) == 6
    sample_a = ds_a[0]
    sample_b = ds_b[0]

    assert sample_a["images"].shape == (3, 3, 32, 32)
    assert sample_a["coords"].shape == (2, 3)
    assert sample_a["radii"].shape == (2,)
    assert sample_a["colors"].shape == (2, 3)
    assert torch.all(sample_a["images"] >= 0.0) and torch.all(sample_a["images"] <= 1.0)
    assert torch.allclose(sample_a["images"], sample_b["images"])
    assert torch.allclose(sample_a["coords"], sample_b["coords"])


def test_bouncing_balls_z_motion_is_observable_in_side_cameras() -> None:
    """Changing a sphere's z coordinate alters side/front camera views."""
    ds = BouncingBalls3DDataset(num_samples=1, num_objects=2, img_size=32, seed=7)
    coords_low = torch.tensor([[0.0, 0.0, -0.45], [0.4, 0.3, 0.0]])
    coords_high = torch.tensor([[0.0, 0.0, 0.45], [0.4, 0.3, 0.0]])
    radii = torch.tensor([0.22, 0.18])

    img_low = ds.render_scene(coords_low, radii)
    img_high = ds.render_scene(coords_high, radii)

    # Side (cam 1) and front (cam 2) cameras directly observe vertical z shifts.
    assert (img_low[1] - img_high[1]).abs().sum() > 1.0
    assert (img_low[2] - img_high[2]).abs().sum() > 1.0


def test_bouncing_balls_invalid_num_objects_raises() -> None:
    """Invalid object count outside [1, 3] raises ValueError."""
    with pytest.raises(ValueError, match="num_objects"):
        BouncingBalls3DDataset(num_samples=2, num_objects=4)


def test_plane_probe_output_shape() -> None:
    """PlaneProbe maps (B, N_p, D) plane tokens to (B, out_dim)."""
    probe = PlaneProbe(num_tokens=24, embed_dim=96, out_dim=4)
    tokens = torch.randn(3, 24, 96)
    preds = probe(tokens)
    assert preds.shape == (3, 4)


def test_datasets_layer_boundary_does_not_import_models_or_training() -> None:
    """Datasets package remains decoupled from models and training."""
    ds_file = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "holo_plane_jepa"
        / "data"
        / "datasets"
        / "bouncing_balls_3d_dataset.py"
    )
    text = ds_file.read_text(encoding="utf-8")
    assert "holo_plane_jepa.nn.models" not in text
    assert "holo_plane_jepa.training" not in text
