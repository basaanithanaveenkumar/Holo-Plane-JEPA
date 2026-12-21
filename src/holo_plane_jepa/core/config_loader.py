"""YAML configuration loader with recursive `_base_` inheritance and schema validation."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from holo_plane_jepa.core.schemas.experiment_config import ExperimentConfig
from holo_plane_jepa.core.schemas.logging_config import LoggingConfig


class ConfigLoader:
    """Loads YAML configs with `_base_` inheritance and Pydantic StrictModel checks."""

    def load(self, config_path: str | Path, validate: bool = True) -> dict[str, Any]:
        """Load, merge, and optionally schema-validate a YAML configuration file."""
        resolved = Path(config_path).expanduser().resolve()
        merged = self._load_recursive(resolved, active_chain=frozenset())
        if validate and merged:
            ExperimentConfig.model_validate(merged)
        return merged

    def load_logging_config(
        self,
        config_path: str | Path = "configs/logging/default.yaml",
    ) -> LoggingConfig:
        """Load and strictly validate a Section 9.7 logging configuration file."""
        resolved = Path(config_path).expanduser().resolve()
        raw = self._load_recursive(resolved, active_chain=frozenset())
        return LoggingConfig.model_validate(raw)

    def _load_recursive(self, path: Path, active_chain: frozenset[Path]) -> dict[str, Any]:
        if path in active_chain:
            raise ValueError(f"Circular _base_ inheritance detected at: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")

        logger.debug("Loading config file: {}", path)
        raw = self._read_yaml_mapping(path)
        base_entries = raw.pop("_base_", None)
        merged: dict[str, Any] = {}

        if base_entries is not None:
            base_list = self._parse_base_entries(base_entries, path)
            next_chain = active_chain | {path}
            for rel_base in base_list:
                base_path = (path.parent / rel_base).resolve()
                base_cfg = self._load_recursive(base_path, active_chain=next_chain)
                merged = self._deep_merge(merged, base_cfg)

        return self._deep_merge(merged, raw)

    @staticmethod
    def _parse_base_entries(base_entries: Any, path: Path) -> list[str]:
        if isinstance(base_entries, str):
            return [base_entries]
        if isinstance(base_entries, list) and all(isinstance(item, str) for item in base_entries):
            return base_entries
        raise ValueError(f"_base_ in {path} must be a path string or list of strings.")

    @staticmethod
    def _read_yaml_mapping(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must parse to a YAML mapping: {path}")  # noqa: TRY004
        return loaded

    @classmethod
    def _deep_merge(cls, base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        result = deepcopy(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = cls._deep_merge(result[key], value)
            else:
                result[key] = deepcopy(value)
        return result
