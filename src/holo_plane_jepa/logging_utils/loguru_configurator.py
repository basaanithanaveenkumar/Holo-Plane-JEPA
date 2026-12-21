"""Centralized loguru setup for console, rotated file sinks, and run metadata.

Configured once in CLI entry points per Section 9.7.
"""

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pydantic
import torch
import yaml
from loguru import logger

from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.logging_utils.stdlib_log_intercept_handler import (
    StdlibLogInterceptHandler,
)


class LoguruConfigurator:
    """Configures loguru sinks, stdlib interception, and Section 9.7 metadata logging."""

    _FORMAT = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
        "run={extra[run]} stage={extra[stage]} step={extra[step]} rank={extra[rank]} | "
        "{name}:{function}:{line} - {message}"
    )

    @classmethod
    def configure(
        cls,
        log_dir: str | Path,
        config: LoggingConfig | None = None,
        rank: int = 0,
        run_name: str = "run",
        stage: str = "train",
    ) -> Path:
        """Configure console and rotated file sinks once and intercept stdlib logging."""
        cfg = config if config is not None else LoggingConfig()
        target_dir = Path(log_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.remove()
        logger.configure(extra={"run": run_name, "stage": stage, "step": 0, "rank": rank})

        if rank == 0:
            logger.add(
                sys.stderr,
                level=cfg.console_level,
                format=cls._FORMAT,
                enqueue=cfg.enqueue,
                diagnose=cfg.diagnose,
            )
            log_file = target_dir / "train.log"
            file_level = cfg.file_level
        else:
            log_file = target_dir / f"train_rank{rank}.log"
            file_level = "WARNING"

        logger.add(
            str(log_file),
            level=file_level,
            format=cls._FORMAT,
            rotation=cfg.rotation,
            retention=None,
            enqueue=cfg.enqueue,
            diagnose=cfg.diagnose,
        )
        cls._intercept_stdlib_logging()
        return log_file

    @staticmethod
    def _intercept_stdlib_logging() -> None:
        logging.basicConfig(handlers=[StdlibLogInterceptHandler()], level=0, force=True)

    @staticmethod
    def _git_info() -> tuple[str, bool]:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
            return commit, dirty
        except (subprocess.SubprocessError, OSError):
            return "unknown", False

    @classmethod
    def log_run_metadata(
        cls,
        cfg: dict[str, Any],
        config_path: str | Path | None,
        seed: int,
        device: str,
        param_counts: dict[str, int] | None = None,
        dataset_sizes: dict[str, int] | None = None,
    ) -> None:
        """Log startup provenance: config, git commit/dirty flag, versions, device, counts."""
        commit, is_dirty = cls._git_info()
        logger.info("Run config_path={} git_commit={} dirty={}", config_path, commit, is_dirty)
        logger.info(
            "Environment seed={} device={} torch={} pydantic={} pyyaml={}",
            seed,
            device,
            torch.__version__,
            pydantic.__version__,
            yaml.__version__,
        )
        if param_counts is not None:
            logger.info("Parameter counts: {}", param_counts)
        if dataset_sizes is not None:
            logger.info("Dataset sizes: {}", dataset_sizes)
        logger.debug("Resolved config:\n{}", yaml.safe_dump(cfg, sort_keys=False))

    @staticmethod
    def log_exception_once(exc: BaseException) -> None:
        """Log an unhandled entry-point exception once with traceback."""
        logger.opt(exception=exc).error("Fatal error: {}", exc)
