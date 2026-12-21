"""Pydantic StrictModel schema for Section 9 config-driven model node graphs."""

from typing import Any

from pydantic import Field

from holo_plane_jepa.core.schemas.strict_model import StrictModel


class NodeGraphConfig(StrictModel):
    """Validated Section 9 model-node graph definition forbidding unknown top-level keys."""

    name: str
    inputs: list[str] = Field(min_length=1)
    nodes: dict[str, dict[str, Any]] = Field(min_length=1)
    outputs: dict[str, str] = Field(min_length=1)
