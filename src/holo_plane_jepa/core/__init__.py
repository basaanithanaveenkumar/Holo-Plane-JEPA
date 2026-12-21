"""Core infrastructure: registries, factory builder, config loader, schemas, and ABCs."""

from holo_plane_jepa.core.base import (
    BaseDataset,
    BaseLoss,
    BaseMetric,
    BaseProcessor,
    BaseVisualizer,
)
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.registries import (
    BLOCKS,
    DATASETS,
    GENERATORS,
    LAYERS,
    LOADERS,
    LOSSES,
    METRICS,
    MODELS,
    OPTIMIZERS,
    PROCESSORS,
    SCHEDULES,
    VISUALIZERS,
)
from holo_plane_jepa.core.registry import Registry
from holo_plane_jepa.core.schemas import ExperimentConfig, LoggingConfig, StrictModel

__all__ = [
    "BLOCKS",
    "DATASETS",
    "GENERATORS",
    "LAYERS",
    "LOADERS",
    "LOSSES",
    "METRICS",
    "MODELS",
    "OPTIMIZERS",
    "PROCESSORS",
    "SCHEDULES",
    "VISUALIZERS",
    "BaseDataset",
    "BaseLoss",
    "BaseMetric",
    "BaseProcessor",
    "BaseVisualizer",
    "ConfigLoader",
    "ExperimentConfig",
    "LoggingConfig",
    "Registry",
    "StrictModel",
    "build_from_cfg",
]
