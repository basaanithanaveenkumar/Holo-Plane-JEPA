"""Validated top-level schema for Holo-Plane-JEPA YAML experiment configs."""

from typing import Any

from pydantic import Field

from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.core.schemas.strict_model import StrictModel


class ExperimentConfig(StrictModel):
    """Top-level validated YAML configuration forbidding unknown top-level keys."""

    seed: int = 42
    device: str = "cpu"
    log_level: str = "INFO"
    experiment: dict[str, Any] | None = None
    dataset: dict[str, Any] | None = None
    model: dict[str, Any] | None = None
    eval: dict[str, Any] | None = None
    logging: LoggingConfig | dict[str, Any] | None = Field(default=None)
