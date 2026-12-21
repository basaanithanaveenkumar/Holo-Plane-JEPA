"""Registered dataset classes."""

from holo_plane_jepa.data.datasets.bouncing_balls_3d_dataset import (
    BouncingBalls3DDataset,
)
from holo_plane_jepa.data.datasets.bouncing_balls_4d_video_dataset import (
    BouncingBalls4DVideoDataset,
)

__all__ = ["BouncingBalls3DDataset", "BouncingBalls4DVideoDataset"]
