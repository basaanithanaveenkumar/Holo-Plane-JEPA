"""Validated schema for Section 9.7 logging configuration (`configs/logging/`)."""

from pydantic import Field

from holo_plane_jepa.core.schemas.strict_model import StrictModel


class LoggingConfig(StrictModel):
    """Loguru and TensorBoard logging settings loaded from `configs/logging/`."""

    console_level: str = "INFO"
    file_level: str = "DEBUG"
    rotation: str = "50 MB"
    enqueue: bool = True
    diagnose: bool = False
    scalar_log_every: int = Field(default=1, ge=1)
    visual_log_every: int = Field(default=50, ge=1)
    param_log_every: int = Field(default=500, ge=1)
