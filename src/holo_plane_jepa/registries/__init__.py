"""MMDetection-style component registries."""

from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import (
    BACKBONES,
    DATASETS,
    LOSSES,
    MODELS,
    PREDICTORS,
    VIEW_LIFTERS,
)
from holo_plane_jepa.registries.registry import Registry

__all__ = [
    "BACKBONES",
    "DATASETS",
    "LOSSES",
    "MODELS",
    "PREDICTORS",
    "VIEW_LIFTERS",
    "Registry",
    "build_from_cfg",
]
