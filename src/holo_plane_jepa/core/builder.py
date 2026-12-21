"""Config-driven factory helper for registered components.

Pattern: Factory — decouples config dictionaries from concrete Python classes.
"""

from copy import deepcopy
from typing import Any

from holo_plane_jepa.core.registry import Registry


def build_from_cfg(cfg: dict[str, Any], registry: Registry, **extra_kwargs: Any) -> Any:
    """Instantiate a registered class from a config dictionary with a ``type`` key.

    Args:
        cfg: Mapping containing ``'type'`` and constructor keyword arguments.
        registry: Target :class:`Registry` containing the component class.
        **extra_kwargs: Runtime keyword arguments (e.g. ``params`` for optimizers).

    Returns:
        Instantiated component object.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"cfg must be a dict, got {type(cfg)!r}")
    if "type" not in cfg:
        raise KeyError(f"Config dict for '{registry.name}' is missing required key 'type'.")

    args = deepcopy(cfg)
    obj_type = args.pop("type")
    if not isinstance(obj_type, str):
        raise TypeError(f"cfg['type'] must be a string, got {type(obj_type)!r}")

    args.update(extra_kwargs)
    cls = registry.get(obj_type)
    return cls(**args)
