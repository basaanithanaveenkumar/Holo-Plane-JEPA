"""Global registry instances for all swappable component families.

Defines the 12 canonical registries required by the modular ML architecture.
"""

from holo_plane_jepa.core.registry import Registry

LAYERS = Registry("layers")
BLOCKS = Registry("blocks")
MODELS = Registry("models")
LOSSES = Registry("losses")
METRICS = Registry("metrics")
DATASETS = Registry("datasets")
LOADERS = Registry("loaders")
PROCESSORS = Registry("processors")
GENERATORS = Registry("generators")
VISUALIZERS = Registry("visualizers")
OPTIMIZERS = Registry("optimizers")
SCHEDULES = Registry("schedules")
