"""Unit tests for DroidStreamingDataset and BridgeV2StreamingDataset."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from holo_plane_jepa.config.config_loader import ConfigLoader
from holo_plane_jepa.datasets.bridge_v2_streaming import BridgeV2StreamingDataset
from holo_plane_jepa.datasets.droid_streaming import DroidStreamingDataset
from holo_plane_jepa.registries.instances import DATASETS


def _pil_img(val: int) -> Image.Image:
    arr = np.full((32, 32, 3), val, dtype=np.uint8)
    return Image.fromarray(arr)


def test_droid_streaming_dataset_buffers_3_cams_and_coords() -> None:
    """DroidStreamingDataset extracts 3 views, resizes to img_size, and extracts 3D state."""
    assert "DroidStreamingDataset" in DATASETS
    rows = [
        {
            "observation.images.exterior_1_left": _pil_img(50),
            "observation.images.exterior_2_left": _pil_img(100),
            "observation.images.wrist_left": _pil_img(150),
            "observation.state": [0.1, -0.2, 0.3, 0.4, 0.5],
        }
        for _ in range(4)
    ]
    ds = DroidStreamingDataset(num_samples=3, img_size=64, sample_iterable=rows)
    assert len(ds) == 3
    assert ds.images.shape == (3, 3, 3, 64, 64)
    assert ds.coords.shape == (3, 1, 3)
    sample = ds[0]
    assert sample["images"].shape == (3, 3, 64, 64)
    assert torch.allclose(sample["coords"], torch.tensor([[0.1, -0.2, 0.3]]))


def test_bridge_v2_streaming_dataset_cycles_fewer_cams_and_configs_load() -> None:
    """BridgeV2StreamingDataset pads <3 cameras cleanly and dataset YAML configs load."""
    assert "BridgeV2StreamingDataset" in DATASETS
    rows = [
        {
            "observation.images.image_0": np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8),
            "observation.images.image_1": None,
            "observation.state": [0.5, 0.6],
        }
        for _ in range(2)
    ]
    ds = BridgeV2StreamingDataset(num_samples=2, img_size=32, sample_iterable=rows)
    assert ds.images.shape == (2, 3, 3, 32, 32)
    assert torch.allclose(ds.coords[0], torch.tensor([[0.5, 0.6, 0.0]]))

    repo_root = Path(__file__).resolve().parents[2]
    droid_cfg = ConfigLoader().load(repo_root / "configs" / "datasets" / "droid_streaming.yaml")
    bridge_cfg = ConfigLoader().load(repo_root / "configs" / "datasets" / "bridge_v2_streaming.yaml")
    assert droid_cfg["dataset"]["type"] == "DroidStreamingDataset"
    assert bridge_cfg["dataset"]["type"] == "BridgeV2StreamingDataset"
