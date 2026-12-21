"""Self-supervised TPV-JEPA training and per-plane linear probe collapse evaluator."""

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import Tensor, nn

import holo_plane_jepa.data
import holo_plane_jepa.hub
import holo_plane_jepa.losses
import holo_plane_jepa.metrics
import holo_plane_jepa.nn
import holo_plane_jepa.training  # noqa: F401
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import DATASETS, METRICS, MODELS
from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.training.checkpoint_manager import CheckpointManager
from holo_plane_jepa.training.trainer import JepaTrainer


class PlaneCollapseEvaluator:
    """Trains or loads a TPV-JEPA model and probes HW, DH, and WD independently."""

    @staticmethod
    def _extract_plane_features(model: nn.Module, images: Tensor) -> dict[str, Tensor]:
        """Extract frozen tri-plane embeddings ``(hw, dh, wd)`` for a batch of views."""
        model.eval()
        with torch.no_grad():
            b, n_cam = images.shape[:2]  # (B, N_cam, C, H, W)
            cam_tokens = model.backbone(images.flatten(0, 1))  # type: ignore[operator]
            cam_tokens = cam_tokens.unflatten(0, (b, n_cam))  # (B, N_cam, N_img, D)
            return model.view_lifter(cam_tokens)  # type: ignore[operator,no-any-return]

    @staticmethod
    def _build_datasets(cfg: dict[str, Any], seed: int) -> tuple[Any, Any]:
        eval_cfg = cfg["eval"]
        train_ds = build_from_cfg(cfg["dataset"], DATASETS)
        val_ds_cfg = dict(cfg["dataset"])
        val_ds_cfg["num_samples"] = int(eval_cfg["val_samples"])
        val_ds_cfg["seed"] = seed + 999
        val_ds = build_from_cfg(val_ds_cfg, DATASETS)
        return train_ds, val_ds

    def evaluate_model(
        self,
        model: nn.Module,
        train_ds: Any,
        val_ds: Any,
        eval_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """Run registered ``PlaneProbeMetric`` on frozen features from ``model``."""
        probe_metric = build_from_cfg(
            {
                "type": "PlaneProbeMetric",
                "probe_steps": int(eval_cfg.get("probe_steps", 150)),
                "probe_lr": float(eval_cfg.get("probe_lr", 5e-3)),
            },
            METRICS,
        )
        train_planes = self._extract_plane_features(model, train_ds.images)
        val_planes = self._extract_plane_features(model, val_ds.images)
        report: dict[str, Any] = probe_metric.compute(
            train_planes=train_planes,
            train_coords=train_ds.coords,
            val_planes=val_planes,
            val_coords=val_ds.coords,
        )
        for plane in ("hw", "dh", "wd"):
            logger.info(
                "Plane {} probe -> std={:.5f}, MSE={:.4f}, R2={:.4f}",
                plane.upper(),
                report[f"std_{plane}"],
                report[f"mse_{plane}"],
                report[f"r2_{plane}"],
            )
        return report

    def run(
        self,
        cfg: dict[str, Any],
        checkpoint_path: str | Path | None = None,
        resume_path: str | Path | None = None,
        rank: int = 0,
        logging_config: LoggingConfig | None = None,
    ) -> dict[str, Any]:
        """Train (or load ``checkpoint_path``) and evaluate independent 3-plane probes."""
        seed = int(cfg.get("seed", 42))
        torch.manual_seed(seed)

        train_ds, val_ds = self._build_datasets(cfg, seed)
        model = build_from_cfg(cfg["model"], MODELS)

        jepa_losses: list[float] = []
        trainer: JepaTrainer | None = None
        if checkpoint_path is not None:
            CheckpointManager.load_weights(model, checkpoint_path, strict=True)
        else:
            trainer = JepaTrainer(
                cfg=cfg,
                model=model,
                train_ds=train_ds,
                rank=rank,
                resume_path=resume_path,
                logging_config=logging_config,
            )
            try:
                jepa_losses, _ = trainer.train()
            except BaseException:
                trainer.close()
                raise

        report = self.evaluate_model(model, train_ds, val_ds, cfg["eval"])
        report["jepa_losses"] = jepa_losses

        if trainer is not None:
            if trainer.tb_logger is not None:
                scalar_metrics: dict[str, float] = {}
                for k, v in report.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        scalar_metrics[f"eval/{k}"] = float(v)
                        scalar_metrics[f"eval/metric/{k}"] = float(v)
                trainer.tb_logger.log_scalars(step=trainer.jepa_steps, metrics=scalar_metrics)
                trainer.tb_logger.log_hparams(
                    hparams={
                        "seed": seed,
                        "jepa_steps": trainer.jepa_steps,
                        "jepa_lr": trainer.jepa_lr,
                        "optimizer": str(cfg["eval"].get("optimizer", "muon")),
                    },
                    metrics={"eval/r2_all_3d": float(report["r2_all_3d"])},
                )
            trainer.close()
        return report
