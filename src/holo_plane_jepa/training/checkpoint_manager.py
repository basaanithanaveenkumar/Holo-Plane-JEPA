"""Checkpoint persistence and resume manager for Holo-Plane-JEPA models and trainers."""

from pathlib import Path
from typing import Any

import torch
import yaml
from loguru import logger
from torch import nn


class CheckpointManager:
    """Saves and restores model weights, optimizer state, step, RNG state, and resolved config."""

    def __init__(self, ckpt_dir: str | Path) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        model: nn.Module,
        step: int,
        cfg: dict[str, Any],
        optimizer: Any | None = None,
        filename: str = "last.pt",
    ) -> Path:
        """Save model, optional optimizer, step, RNG state, and resolved YAML config."""
        ckpt_path = self.ckpt_dir / filename
        payload: dict[str, Any] = {
            "step": int(step),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "rng_state": torch.get_rng_state(),
            "config": cfg,
        }
        torch.save(payload, ckpt_path)
        resolved_yaml = self.ckpt_dir / "resolved_config.yaml"
        resolved_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        logger.info("Saved checkpoint to {} (step={})", ckpt_path, step)
        return ckpt_path

    @staticmethod
    def load_weights(
        model: nn.Module,
        checkpoint_path: str | Path,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load weights only into ``model`` and log any missing or unexpected keys."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = payload.get("model_state_dict", payload)
        incompatible = model.load_state_dict(state_dict, strict=strict)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            logger.warning(
                "Unmatched weights loading {}: missing={}, unexpected={}",
                path,
                incompatible.missing_keys,
                incompatible.unexpected_keys,
            )
        else:
            logger.info("Loaded checkpoint weights cleanly from {}", path)
        return payload

    @classmethod
    def resume(
        cls,
        model: nn.Module,
        optimizer: Any,
        checkpoint_path: str | Path,
    ) -> int:
        """Restore weights, optimizer state, RNG state, and return the saved step count."""
        payload = cls.load_weights(model, checkpoint_path, strict=True)
        opt_state = payload.get("optimizer_state_dict")
        if opt_state is not None and hasattr(optimizer, "load_state_dict"):
            optimizer.load_state_dict(opt_state)
        rng_state = payload.get("rng_state")
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        step = int(payload.get("step", 0))
        logger.info("Resumed training state from {} at step {}", checkpoint_path, step)
        return step
