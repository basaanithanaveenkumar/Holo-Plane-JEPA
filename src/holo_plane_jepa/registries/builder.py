"""Config-driven factory helper for registered components."""

from copy import deepcopy
from typing import Any

from holo_plane_jepa.registries.registry import Registry


def build_from_cfg(cfg: dict[str, Any], registry: Registry) -> Any:
    """Instantiate a registered class from a configuration dictionary.

    Args:
        cfg: Mapping containing a `'type'` key and constructor keyword arguments.
        registry: Registry instance containing the target component class.

    Returns:
        Instantiated module object.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"cfg must be a dict, got {type(cfg)!r}")
    if "type" not in cfg:
        raise KeyError(f"Config dict for '{registry.name}' is missing required key 'type'.")

    args = deepcopy(cfg)
    obj_type = args.pop("type")
    if not isinstance(obj_type, str):
        raise TypeError(f"cfg['type'] must be a string, got {type(obj_type)!r}")

    cls = registry.get(obj_type)
    return cls(**args)
