"""Checkpoint key mapper from legacy JepaModel state_dict to Section 9 ConfigGraphModel."""

from torch import Tensor


class GraphCheckpointMapper:
    """Remaps legacy ``JepaModel`` checkpoint keys into ``ConfigGraphModel`` node paths."""

    @staticmethod
    def map_jepa_to_graph(legacy_state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        """Map ``context_encoder.*`` and ``predictor.*`` keys into ``nodes.<name>.*``."""
        mapped: dict[str, Tensor] = {}
        for key, value in legacy_state_dict.items():
            if key.startswith(("context_encoder.", "predictor.")):
                mapped[f"nodes.{key}"] = value
        return mapped
