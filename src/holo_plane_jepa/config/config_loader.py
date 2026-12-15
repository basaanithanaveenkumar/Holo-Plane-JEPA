"""YAML configuration loader with recursive `_base_` inheritance."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


class ConfigLoader:
    """Loads YAML configuration files supporting `_base_` inheritance and overrides.

    A config file may declare `_base_: path/to/base.yaml` or a list of base
    paths resolved relative to the declaring file. Child keys deep-merge over
    base dictionaries in order.
    """

    def load(self, config_path: str | Path) -> dict[str, Any]:
        """Load and resolve a YAML config file into a plain dictionary.

        Args:
            config_path: Path to the root or experiment YAML configuration.

        Returns:
            Fully merged configuration dictionary without `_base_` metadata.
        """
        resolved = Path(config_path).expanduser().resolve()
        return self._load_recursive(resolved, active_chain=frozenset())

    def _load_recursive(
        self,
        path: Path,
        active_chain: frozenset[Path],
    ) -> dict[str, Any]:
        if path in active_chain:
            raise ValueError(f"Circular _base_ inheritance detected at: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")

        logger.debug("Loading config file: {}", path)
        raw = self._read_yaml_mapping(path)

        base_entries = raw.pop("_base_", None)
        merged: dict[str, Any] = {}

        if base_entries is not None:
            if isinstance(base_entries, str):
                base_list = [base_entries]
            elif isinstance(base_entries, list) and all(
                isinstance(item, str) for item in base_entries
            ):
                base_list = base_entries
            else:
                raise ValueError(
                    f"_base_ in {path} must be a path string or list of strings."
                )

            next_chain = active_chain | {path}
            for rel_base in base_list:
                base_path = (path.parent / rel_base).resolve()
                base_cfg = self._load_recursive(base_path, active_chain=next_chain)
                merged = self._deep_merge(merged, base_cfg)

        return self._deep_merge(merged, raw)

    @staticmethod
    def _read_yaml_mapping(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)

        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must parse to a YAML mapping: {path}")
        return loaded

    @classmethod
    def _deep_merge(
        cls,
        base: dict[str, Any],
        override: dict[str, Any],
    ) -> dict[str, Any]:
        result = deepcopy(base)
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = cls._deep_merge(result[key], value)
            else:
                result[key] = deepcopy(value)
        return result
