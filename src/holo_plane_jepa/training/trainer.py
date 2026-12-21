"""Self-supervised JEPA training engine with Section 9.7 metrics, visuals, and resume."""

import time
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import LOADERS, METRICS, OPTIMIZERS, SCHEDULES
from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.logging_utils.tensorboard_logger import TensorBoardExperimentLogger
from holo_plane_jepa.training.checkpoint_manager import CheckpointManager
from holo_plane_jepa.visualization.attention_visualizer import AttentionVisualizer
from holo_plane_jepa.visualization.image_canvas import ImageCanvas
from holo_plane_jepa.visualization.pca_visualizer import PcaVisualizer
from holo_plane_jepa.visualization.tpv_diagnostics_visualizer import TpvDiagnosticsVisualizer


class JepaTrainer:
    """Runs config-driven JEPA training with checkpoints, resume, and TensorBoard logging."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model: nn.Module,
        train_ds: Any,
        rank: int = 0,
        resume_path: str | Path | None = None,
        logging_config: LoggingConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.eval_cfg = cfg["eval"]
        self.rank = rank
        self.jepa_steps = int(self.eval_cfg.get("jepa_steps", 40))
        self.jepa_lr = float(self.eval_cfg.get("jepa_lr", 1e-3))

        loader_cfg = self.eval_cfg.get("loader") or {
            "type": "TorchDataLoaderBuilder",
            "batch_size": int(self.eval_cfg.get("batch_size", 16)),
            "shuffle": True,
        }
        self.loader = build_from_cfg(loader_cfg, LOADERS).build(train_ds)
        self.optimizer = self._build_optimizer()
        self.layer_sched = self._build_layer_schedule()
        self.throughput_metric = build_from_cfg({"type": "ThroughputMetric"}, METRICS)

        self.start_step = 0
        if resume_path is not None:
            self.start_step = CheckpointManager.resume(self.model, self.optimizer, resume_path)

        tb_cfg = self.eval_cfg.get("tensorboard") or {}
        self.tb_logger = (
            TensorBoardExperimentLogger(
                log_dir=str(tb_cfg.get("log_dir", "runs/tpv_jepa")),
                rank=rank,
                purge_step=self.start_step if resume_path is not None else None,
            )
            if tb_cfg.get("enabled", False)
            else None
        )
        default_scalar = logging_config.scalar_log_every if logging_config is not None else 1
        default_param = logging_config.param_log_every if logging_config is not None else 500
        default_visual = (
            logging_config.visual_log_every
            if logging_config is not None
            else max(1, min(50, max(1, self.jepa_steps)))
        )
        self.scalar_log_every = max(1, int(tb_cfg.get("scalar_log_every", default_scalar)))
        self.param_log_every = max(1, int(tb_cfg.get("param_log_every", default_param)))
        self.visual_log_every = max(1, int(tb_cfg.get("visual_log_every", default_visual)))
        ckpt_dir = self.eval_cfg.get("ckpt_dir") or (
            tb_cfg.get("log_dir") if tb_cfg.get("enabled", False) else None
        )
        self.ckpt_mgr = CheckpointManager(ckpt_dir) if (ckpt_dir and rank == 0) else None
        lifter: Any = model.view_lifter
        self.plane_shapes = {
            "hw": (int(lifter.tpv_h), int(lifter.tpv_w)),
            "dh": (int(lifter.tpv_z), int(lifter.tpv_h)),
            "wd": (int(lifter.tpv_w), int(lifter.tpv_z)),
        }

    def _build_optimizer(self) -> Any:
        opt_name = str(self.eval_cfg.get("optimizer", "muon")).lower()
        online_params = [p for p in self.model.parameters() if p.requires_grad]
        return build_from_cfg({"type": opt_name, "lr": self.jepa_lr}, OPTIMIZERS, params=online_params)

    def _build_layer_schedule(self) -> Any | None:
        sc = self.eval_cfg.get("layer_schedule") or {}
        if not sc.get("enabled", False):
            return None
        return build_from_cfg(
            {
                "type": "LayerFreezeSchedule",
                "active_layers": int(sc.get("active_layers", 2)),
                "window_steps": int(sc.get("window_steps", 10)),
                "scope": str(sc.get("scope", "per_component")),
                "target_mode": str(sc.get("target_mode", "independent")),
                "seed": int(sc.get("seed", self.cfg.get("seed", 42))),
            },
            SCHEDULES,
            model=self.model,
        )

    def _check_finite_losses(self, step_num: int, out: dict[str, Any]) -> None:
        for key, val in out.items():
            if (key == "loss" or key.startswith("loss_")) and torch.is_tensor(val) and not bool(torch.isfinite(val).all().item()):
                logger.error("Non-finite loss '{}'={} detected at step {}", key, val.item(), step_num)

    def _compute_grad_norm(self) -> float:
        norms = [
            float(p.grad.detach().float().norm().item()) ** 2
            for p in self.model.parameters()
            if p.grad is not None
        ]
        return float(sum(norms) ** 0.5)

    def _log_step_scalars(
        self,
        step_num: int,
        out: dict[str, Any],
        grad_norm: float,
        batch_size: int,
        elapsed: float,
    ) -> None:
        if self.tb_logger is None:
            return
        total_val = float(out["loss"].detach().item())
        scalars: dict[str, float] = {
            "loss/total": total_val,
            "train/loss/total": total_val,
            "optim/learning_rate": self.jepa_lr,
            "optim/grad_norm": grad_norm,
        }
        scalars.update(self.throughput_metric.compute(batch_size, max(elapsed, 1e-6)))
        for k in ("loss_hw", "loss_dh", "loss_wd", "loss_align", "loss_balance", "loss_mode_div", "loss_infomax"):
            if k in out and torch.is_tensor(out[k]):
                val = float(out[k].detach().item())
                short = k.removeprefix("loss_")
                scalars[f"loss/{short}"] = val
                scalars[f"train/loss/{short}"] = val
        self.tb_logger.log_scalars(step=step_num, metrics=scalars)

    def _log_step_visuals(self, step_num: int, images: torch.Tensor, out: dict[str, Any]) -> None:
        if self.tb_logger is None or "lifted_planes" not in out:
            return
        lifted = out["lifted_planes"]
        pred_map = {p: out[f"pred_{p}"] for p in ("hw", "dh", "wd")}
        tgt_map = {p: out[f"target_{p}"] for p in ("hw", "dh", "wd")}
        self.tb_logger.log_scalars(step_num, PcaVisualizer.compute_representation_metrics(lifted, pred_map, tgt_map))
        self.tb_logger.log_scalars(step_num, TpvDiagnosticsVisualizer.compute_tpv_diagnostics(lifted, self.plane_shapes))
        self.tb_logger.log_image("visuals/original_vs_lifted_pca", PcaVisualizer.build_original_vs_lifted_panel(images, lifted, self.plane_shapes), step_num)
        self.tb_logger.log_image("diag/joint_vs_per_plane_pca", TpvDiagnosticsVisualizer.build_joint_vs_per_plane_pca(lifted, self.plane_shapes), step_num)
        self.tb_logger.log_image("diag/l2_norm_and_query_cos", TpvDiagnosticsVisualizer.build_l2_norm_and_query_cos_panel(lifted, self.plane_shapes), step_num)
        self.tb_logger.log_image("diag/kmeans_clusters", TpvDiagnosticsVisualizer.build_kmeans_panel(lifted, self.plane_shapes), step_num)
        self.tb_logger.log_image("diag/volumetric_z_slices", TpvDiagnosticsVisualizer.build_volumetric_z_slices_panel(lifted, self.plane_shapes), step_num)
        self.tb_logger.log_image("diag/svd_spectrum", TpvDiagnosticsVisualizer.build_svd_spectrum_panel(lifted), step_num)

        if "target_indices" in out:
            self.tb_logger.log_image("visuals/target_vs_predicted_pca", PcaVisualizer.build_target_vs_predicted_panel(images, tgt_map, pred_map, out["target_indices"], self.plane_shapes), step_num)
            sim_p, sim_m = TpvDiagnosticsVisualizer.build_batch_similarity_and_cos_err(pred_map, tgt_map, out["target_indices"], self.plane_shapes)
            self.tb_logger.log_scalars(step_num, sim_m)
            self.tb_logger.log_image("diag/batch_sim_and_cos_err", sim_p, step_num)
        self._log_attention_panels(step_num, images, lifted, out)
        if step_num == self.jepa_steps:
            chunks, labels = [], []
            for p in ("hw", "dh", "wd"):
                lp = lifted[p][0].detach().float().cpu()
                pp, tp = ImageCanvas.select_best_mode(pred_map[p].detach().float().cpu(), tgt_map[p].detach().float().cpu())
                chunks.extend([lp, pp[0], tp[0]])
                labels.extend([f"lifted_{p}"] * lp.shape[0] + [f"pred_{p}"] * pp[0].shape[0] + [f"target_{p}"] * tp[0].shape[0])
            self.tb_logger.log_embeddings("embeddings/lifted_pred_target", torch.cat(chunks, dim=0), metadata=labels, step=step_num)

    def _log_attention_panels(self, step_num: int, images: torch.Tensor, lifted: dict[str, torch.Tensor], out: dict[str, Any]) -> None:
        if self.tb_logger is None:
            return
        vit_attn = getattr(self.model.backbone.blocks[-1].attn, "last_attn_weights", None)  # type: ignore[union-attr,index]
        if vit_attn is not None:
            self.tb_logger.log_image("visuals/vit_attention_overlay", AttentionVisualizer.build_vit_attention_overlay_panel(images, vit_attn), step_num)
            self.tb_logger.log_image("visuals/vit_attention_heads_raw", AttentionVisualizer.build_vit_attention_heads_raw_panel(images, vit_attn), step_num)
        self_a = getattr(self.model.view_lifter.self_attns[-1], "last_attn_weights", None)  # type: ignore[union-attr,index]
        cross_a = getattr(self.model.view_lifter.cross_attns[-1], "last_attn_weights", None)  # type: ignore[union-attr,index]
        if self_a is not None and cross_a is not None:
            self.tb_logger.log_image("visuals/tpv_plane_attention", AttentionVisualizer.build_tpv_plane_attention_panel(images, self_a, cross_a, self.plane_shapes), step_num)
            self.tb_logger.log_image("diag/ica_ref_points", TpvDiagnosticsVisualizer.build_ica_ref_points_panel(images, self.model.view_lifter, lifted), step_num)  # type: ignore[arg-type]
            self.tb_logger.log_image("diag/cvha_cross_plane_affinity", TpvDiagnosticsVisualizer.build_cvha_cross_plane_affinity(self_a, lifted, self.plane_shapes), step_num)

    def train(self) -> tuple[list[float], Path | None]:
        """Run ``jepa_steps`` optimization steps with optional TensorBoard logging and checkpointing."""
        if self.tb_logger is not None:
            self.tb_logger.log_config(self.cfg, step=self.start_step)

        losses: list[float] = []
        self.model.train()
        data_iter = iter(self.loader)
        t_start = time.perf_counter()
        for step in range(self.start_step, self.jepa_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.loader)
                batch = next(data_iter)
            step_t0 = time.perf_counter()
            step_num = step + 1
            with logger.contextualize(step=step_num):
                should_vis = self.tb_logger is not None and (
                    step_num % self.visual_log_every == 0 or step == self.start_step or step_num == self.jepa_steps
                )
                if should_vis:
                    AttentionVisualizer.set_attention_capture(self.model, True)
                if self.layer_sched is not None:
                    self.layer_sched.apply_online(step=step, model=self.model)
                self.optimizer.zero_grad(set_to_none=True)
                out = self.model(batch["images"])
                self._check_finite_losses(step_num, out)
                out["loss"].backward()
                grad_norm = self._compute_grad_norm() if self.tb_logger is not None else 0.0
                self.optimizer.step()
                if self.layer_sched is not None:
                    self.layer_sched.update_target(step=step, model=self.model)
                else:
                    self.model.update_target_encoder()  # type: ignore[operator]
                losses.append(float(out["loss"].detach().item()))
                if self.tb_logger is not None and (
                    step_num % self.scalar_log_every == 0 or step == self.start_step or step_num == self.jepa_steps
                ):
                    self._log_step_scalars(step_num, out, grad_norm, int(batch["images"].shape[0]), time.perf_counter() - step_t0)
                if should_vis:
                    self._log_step_visuals(step_num, batch["images"], out)
                    AttentionVisualizer.set_attention_capture(self.model, False)
                if self.tb_logger is not None and (
                    step_num % self.param_log_every == 0 or step == self.start_step or step_num == self.jepa_steps
                ):
                    self.tb_logger.log_all_parameters(step=step_num, model=self.model, include_histograms=True)

        if self.layer_sched is not None:
            self.layer_sched.unfreeze_online(self.model)
        ckpt_path = self.ckpt_mgr.save(self.model, self.jepa_steps, self.cfg, optimizer=self.optimizer) if self.ckpt_mgr is not None else None
        if losses:
            logger.info("JEPA training finished ({} steps, {:.2f}s): loss {:.4f} -> {:.4f}", len(losses), time.perf_counter() - t_start, losses[0], losses[-1])
        return losses, ckpt_path

    def close(self) -> None:
        """Flush and close TensorBoard writer."""
        if self.tb_logger is not None:
            self.tb_logger.close()
