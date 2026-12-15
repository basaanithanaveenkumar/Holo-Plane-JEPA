"""Global registry instances for swappable model and data components."""

from holo_plane_jepa.registries.registry import Registry

BACKBONES = Registry("backbones")
DATASETS = Registry("datasets")
VIEW_LIFTERS = Registry("view_lifters")
PREDICTORS = Registry("predictors")
LOSSES = Registry("losses")
MODELS = Registry("models")
