"""Handler routing Python standard-library logging records into loguru.

Used exclusively by logging_utils/loguru_configurator.py (Section 9.7).
"""

import logging
from types import FrameType

from loguru import logger


class StdlibLogInterceptHandler(logging.Handler):
    """Forwards third-party stdlib ``logging`` records into ``loguru``."""

    def emit(self, record: logging.LogRecord) -> None:
        """Convert a stdlib LogRecord into a structured loguru log call."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame: FrameType | None = logging.currentframe()
        depth = 2
        while frame is not None and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())
