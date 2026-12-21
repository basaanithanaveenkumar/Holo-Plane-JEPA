"""Base abstract interfaces for swappable ML components."""

from holo_plane_jepa.core.base.base_dataset import BaseDataset
from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.base.base_metric import BaseMetric
from holo_plane_jepa.core.base.base_processor import BaseProcessor
from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer

__all__ = [
    "BaseDataset",
    "BaseLoss",
    "BaseMetric",
    "BaseProcessor",
    "BaseVisualizer",
]
