"""Self-supervised TPV-JEPA training and per-plane linear probe collapse evaluator."""

from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader

import holo_plane_jepa.data  # noqa: F401
import holo_plane_jepa.hub  # noqa: F401
import holo_plane_jepa.losses  # noqa: F401
import holo_plane_jepa.nn.models  # noqa: F401
import holo_plane_jepa.nn  # noqa: F401
from holo_plane_jepa.nn.layers.heads.plane_probe import PlaneProbe
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import DATASETS, MODELS
from holo_plane_jepa.training.layer_freeze_schedule import LayerFreezeSchedule
from holo_plane_jepa.training.muon_adamw_optimizer import MuonAdamWOptimizer
from holo_plane_jepa.training.representation_visualizer import RepresentationVisualizer
from holo_plane_jepa.logging_utils.tensorboard_logger import TensorBoardExperimentLogger
from holo_plane_jepa.training.tpv_diagnostics_visualizer import TpvDiagnosticsVisualizer


class PlaneCollapseEvaluator:
    """Trains TriPlaneJepaModel on 3D scenes and probes HW, DH, and WD independently."""

    @staticmethod
    def _extract_plane_features(
        model: torch.nn.Module,
        images: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Extract frozen tri-plane embeddings (hw, dh, wd) for a batch of views."""
        model.eval()
        with torch.no_grad():
            b, n_cam, _, _, _ = images.shape  # (B, N_cam, C, H, W)
            cam_tokens = model.backbone(images.flatten(0, 1))  # (B * N_cam, N_img, D)
            cam_tokens = cam_tokens.unflatten(0, (b, n_cam))  # (B, N_cam, N_img, D)
            return model.view_lifter(cam_tokens)

    @staticmethod
    def _compute_r2(preds: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute coefficient of determination (R^2) over flattened coordinates."""
        ss_res = float(((targets - preds) ** 2).sum().item())
        mean_tgt = targets.mean(dim=0, keepdim=True)
        ss_tot = float(((targets - mean_tgt) ** 2).sum().item())
        if ss_tot <= 1e-8:
            return 0.0
        return 1.0 - (ss_res / ss_tot)

    @classmethod
    def _fit_and_eval_probe(
        cls,
        train_feats: torch.Tensor,
        train_targets: torch.Tensor,
        val_feats: torch.Tensor,
        val_targets: torch.Tensor,
        steps: int,
        lr: float,
    ) -> tuple[float, float]:
        """Fit a linear PlaneProbe on frozen plane tokens and return (val_mse, val_r2)."""
        probe = PlaneProbe(
            num_tokens=train_feats.shape[1],
            embed_dim=train_feats.shape[2],
            out_dim=train_targets.shape[1],
        )
        optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)

        probe.train()
        for _ in range(steps):
            optimizer.zero_grad()
            preds = probe(train_feats)
            loss = F.mse_loss(preds, train_targets)
            loss.backward()
            optimizer.step()

        probe.eval()
        with torch.no_grad():
            val_preds = probe(val_feats)
            val_mse = float(F.mse_loss(val_preds, val_targets).item())
            val_r2 = cls._compute_r2(val_preds, val_targets)
        return val_mse, val_r2

    def run(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Run self-supervised TPV-JEPA training and independent 3-plane probing."""
        seed = int(cfg.get("seed", 42))
        torch.manual_seed(seed)

        eval_cfg = cfg["eval"]
        train_ds = build_from_cfg(cfg["dataset"], DATASETS)

        val_ds_cfg = dict(cfg["dataset"])
        val_ds_cfg["num_samples"] = int(eval_cfg["val_samples"])
        val_ds_cfg["seed"] = seed + 999
        val_ds = build_from_cfg(val_ds_cfg, DATASETS)

        model = build_from_cfg(cfg["model"], MODELS)
        batch_size = int(eval_cfg.get("batch_size", 16))
        jepa_steps = int(eval_cfg.get("jepa_steps", 40))
        probe_steps = int(eval_cfg.get("probe_steps", 150))
        jepa_lr = float(eval_cfg.get("jepa_lr", 1e-3))
        probe_lr = float(eval_cfg.get("probe_lr", 5e-3))

        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        online_params = [p for p in model.parameters() if p.requires_grad]
        optimizer_name = str(eval_cfg.get("optimizer", "muon")).lower()
        if optimizer_name == "muon":
            optimizer: Any = MuonAdamWOptimizer(online_params, lr=jepa_lr)
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(online_params, lr=jepa_lr)
        else:
            raise ValueError(f"Unsupported optimizer {optimizer_name!r}; expected 'muon' or 'adamw'.")

        tb_cfg = eval_cfg.get("tensorboard") or {}
        tb_logger = (
            TensorBoardExperimentLogger(log_dir=str(tb_cfg.get("log_dir", "runs/tpv_jepa")))
            if tb_cfg.get("enabled", False)
            else None
        )
        param_log_every = max(1, int(tb_cfg.get("param_log_every", 500)))
        visual_log_every = max(1, int(tb_cfg.get("visual_log_every", max(1, min(50, jepa_steps)))))
        if tb_logger is not None:
            tb_logger.log_config(cfg, step=0)
        plane_shapes = {
            "hw": (int(model.view_lifter.tpv_h), int(model.view_lifter.tpv_w)),
            "dh": (int(model.view_lifter.tpv_z), int(model.view_lifter.tpv_h)),
            "wd": (int(model.view_lifter.tpv_w), int(model.view_lifter.tpv_z)),
        }

        sched_cfg = eval_cfg.get("layer_schedule") or {}
        layer_sched = (
            LayerFreezeSchedule(
                model=model,
                active_layers=int(sched_cfg.get("active_layers", 2)),
                window_steps=int(sched_cfg.get("window_steps", 10)),
                scope=str(sched_cfg.get("scope", "per_component")),
                target_mode=str(sched_cfg.get("target_mode", "independent")),
                seed=int(sched_cfg.get("seed", seed)),
            )
            if sched_cfg.get("enabled", False)
            else None
        )

        jepa_losses: list[float] = []
        model.train()
        data_iter = iter(loader)
        for step in range(jepa_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            if layer_sched is not None:
                layer_sched.apply_online(step=step, model=model)

            step_num = step + 1
            should_log_visuals = (
                tb_logger is not None
                and (step_num % visual_log_every == 0 or step == 0 or step_num == jepa_steps)
            )
            if should_log_visuals:
                RepresentationVisualizer.set_attention_capture(model, True)

            optimizer.zero_grad(set_to_none=True)
            out = model(batch["images"])
            out["loss"].backward()
            optimizer.step()
            if layer_sched is not None:
                layer_sched.update_target(step=step, model=model)
            else:
                model.update_target_encoder()

            loss_val = float(out["loss"].detach().item())
            jepa_losses.append(loss_val)
            if tb_logger is not None:
                step_num = step + 1
                step_scalars: dict[str, float] = {"loss/total": loss_val}
                for key in ("loss_hw", "loss_dh", "loss_wd", "loss_align", "loss_balance", "loss_mode_div", "loss_infomax"):
                    if key in out and torch.is_tensor(out[key]):
                        step_scalars[f"loss/{key.removeprefix('loss_')}"] = float(out[key].detach().item())
                for plane in ("hw", "dh", "wd"):
                    for diag in ("entropy", "active_modes", "sim_max", "prob_max"):
                        full_key = f"{diag}_{plane}"
                        if full_key in out and torch.is_tensor(out[full_key]):
                            step_scalars[f"router/{full_key}"] = float(out[full_key].detach().item())
                tb_logger.log_scalars(step=step_num, metrics=step_scalars)

                if should_log_visuals:
                    if "lifted_planes" in out and "target_indices" in out:
                        pred_map = {p: out[f"pred_{p}"] for p in ("hw", "dh", "wd")}
                        tgt_map = {p: out[f"target_{p}"] for p in ("hw", "dh", "wd")}
                        tb_logger.log_scalars(
                            step=step_num,
                            metrics=RepresentationVisualizer.compute_representation_metrics(
                                lifted_planes=out["lifted_planes"],
                                pred_planes=pred_map,
                                target_planes=tgt_map,
                            ),
                        )
                        tb_logger.log_image(
                            "visuals/original_vs_lifted_pca",
                            RepresentationVisualizer.build_original_vs_lifted_panel(
                                images=batch["images"],
                                lifted_planes=out["lifted_planes"],
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "visuals/target_vs_predicted_pca",
                            RepresentationVisualizer.build_target_vs_predicted_panel(
                                images=batch["images"],
                                target_planes=tgt_map,
                                pred_planes=pred_map,
                                target_indices=out["target_indices"],
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        if step_num == jepa_steps:
                            emb_chunks: list[torch.Tensor] = []
                            emb_labels: list[str] = []
                            for plane in ("hw", "dh", "wd"):
                                lifted_p = out["lifted_planes"][plane][0].detach().float().cpu()
                                pred_p, tgt_p = RepresentationVisualizer._select_best_mode(
                                    pred_map[plane].detach().float().cpu(),
                                    tgt_map[plane].detach().float().cpu(),
                                )
                                emb_chunks.extend([lifted_p, pred_p[0], tgt_p[0]])
                                emb_labels.extend([f"lifted_{plane}"] * lifted_p.shape[0])
                                emb_labels.extend([f"pred_{plane}"] * pred_p[0].shape[0])
                                emb_labels.extend([f"target_{plane}"] * tgt_p[0].shape[0])
                            tb_logger.log_embeddings(
                                "embeddings/lifted_pred_target",
                                torch.cat(emb_chunks, dim=0),
                                metadata=emb_labels,
                                step=step_num,
                            )

                    vit_attn = getattr(model.backbone.blocks[-1].attn, "last_attn_weights", None)
                    if vit_attn is not None:
                        tb_logger.log_image(
                            "visuals/vit_attention_overlay",
                            RepresentationVisualizer.build_vit_attention_overlay_panel(
                                images=batch["images"],
                                vit_attn=vit_attn,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "visuals/vit_attention_heads_raw",
                            RepresentationVisualizer.build_vit_attention_heads_raw_panel(
                                images=batch["images"],
                                vit_attn=vit_attn,
                            ),
                            step=step_num,
                        )

                    tpv_self_attn = getattr(model.view_lifter.self_attns[-1], "last_attn_weights", None)
                    tpv_cross_attn = getattr(model.view_lifter.cross_attns[-1], "last_attn_weights", None)
                    if tpv_self_attn is not None and tpv_cross_attn is not None:
                        tb_logger.log_image(
                            "visuals/tpv_plane_attention",
                            RepresentationVisualizer.build_tpv_plane_attention_panel(
                                images=batch["images"],
                                self_attn=tpv_self_attn,
                                cross_attn=tpv_cross_attn,
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )

                    pred_attns: dict[str, torch.Tensor] = {}
                    for plane in ("hw", "dh", "wd"):
                        pred_mod = getattr(model, f"predictor_{plane}")
                        if hasattr(pred_mod, "blocks"):
                            w = getattr(pred_mod.blocks[-1].attn, "last_attn_weights", None)
                        elif hasattr(pred_mod, "mode_predictors"):
                            w = getattr(pred_mod.mode_predictors[0].blocks[-1].attn, "last_attn_weights", None)
                        else:
                            w = None
                        if w is not None:
                            pred_attns[plane] = w
                    if len(pred_attns) == 3 and "target_indices" in out:
                        tb_logger.log_image(
                            "visuals/predictor_tpv_attention",
                            RepresentationVisualizer.build_predictor_attention_panel(
                                images=batch["images"],
                                pred_attns=pred_attns,
                                target_indices=out["target_indices"],
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                    RepresentationVisualizer.set_attention_capture(model, False)

                    if "lifted_planes" in out:
                        lifted = out["lifted_planes"]
                        tb_logger.log_scalars(
                            step=step_num,
                            metrics=TpvDiagnosticsVisualizer.compute_tpv_diagnostics(
                                planes=lifted,
                                plane_shapes=plane_shapes,
                            ),
                        )
                        tb_logger.log_image(
                            "diag/joint_vs_per_plane_pca",
                            TpvDiagnosticsVisualizer.build_joint_vs_per_plane_pca(
                                planes=lifted,
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "diag/l2_norm_and_query_cos",
                            TpvDiagnosticsVisualizer.build_l2_norm_and_query_cos_panel(
                                planes=lifted,
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "diag/kmeans_clusters",
                            TpvDiagnosticsVisualizer.build_kmeans_panel(
                                planes=lifted,
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "diag/volumetric_z_slices",
                            TpvDiagnosticsVisualizer.build_volumetric_z_slices_panel(
                                planes=lifted,
                                plane_shapes=plane_shapes,
                            ),
                            step=step_num,
                        )
                        tb_logger.log_image(
                            "diag/svd_spectrum",
                            TpvDiagnosticsVisualizer.build_svd_spectrum_panel(planes=lifted),
                            step=step_num,
                        )
                        if hasattr(model.view_lifter, "_project_to_cameras"):
                            tb_logger.log_image(
                                "diag/ica_ref_points",
                                TpvDiagnosticsVisualizer.build_ica_ref_points_panel(
                                    images=batch["images"],
                                    view_lifter=model.view_lifter,
                                    planes=lifted,
                                ),
                                step=step_num,
                            )
                        if tpv_self_attn is not None:
                            tb_logger.log_image(
                                "diag/cvha_cross_plane_affinity",
                                TpvDiagnosticsVisualizer.build_cvha_cross_plane_affinity(
                                    self_attn=tpv_self_attn,
                                    planes=lifted,
                                    plane_shapes=plane_shapes,
                                ),
                                step=step_num,
                            )
                        if "target_indices" in out:
                            sim_panel, sim_metrics = TpvDiagnosticsVisualizer.build_batch_similarity_and_cos_err(
                                pred_planes=pred_map,
                                target_planes=tgt_map,
                                target_indices=out["target_indices"],
                                plane_shapes=plane_shapes,
                            )
                            tb_logger.log_scalars(step=step_num, metrics=sim_metrics)
                            tb_logger.log_image("diag/batch_sim_and_cos_err", sim_panel, step=step_num)

                if step_num % param_log_every == 0 or step == 0 or step_num == jepa_steps:
                    tb_logger.log_all_parameters(step=step_num, model=model, include_histograms=True)

        if layer_sched is not None:
            layer_sched.unfreeze_online(model)

        if jepa_losses:
            logger.info(
                "JEPA training finished ({} steps): loss {:.4f} -> {:.4f}",
                jepa_steps,
                jepa_losses[0],
                jepa_losses[-1],
            )
        else:
            logger.info("JEPA training skipped (0 steps); probing initial features.")

        # Extract frozen tri-plane features for independent plane probing.
        train_planes = self._extract_plane_features(model, train_ds.images)
        val_planes = self._extract_plane_features(model, val_ds.images)

        plane_targets = {
            "hw": (0, 1),  # (x, y)
            "dh": (1, 2),  # (y, z)
            "wd": (0, 2),  # (x, z)
        }

        report: dict[str, Any] = {"jepa_losses": jepa_losses}
        for plane, axes in plane_targets.items():
            val_feats = val_planes[plane]
            batch_std = float(val_feats.std(dim=0).mean().item())
            train_tgt = train_ds.coords[:, :, list(axes)].flatten(1, 2)
            val_tgt = val_ds.coords[:, :, list(axes)].flatten(1, 2)
            mse, r2 = self._fit_and_eval_probe(
                train_feats=train_planes[plane],
                train_targets=train_tgt,
                val_feats=val_feats,
                val_targets=val_tgt,
                steps=probe_steps,
                lr=probe_lr,
            )
            report[f"std_{plane}"] = batch_std
            report[f"mse_{plane}"] = mse
            report[f"r2_{plane}"] = r2
            logger.info(
                "Plane {} probe -> std={:.5f}, MSE={:.4f}, R2={:.4f}",
                plane.upper(),
                batch_std,
                mse,
                r2,
            )

        r2_hw = report["r2_hw"]
        r2_dh = report["r2_dh"]
        r2_wd = report["r2_wd"]
        all_train_feats = torch.cat([train_planes[p] for p in ("hw", "dh", "wd")], dim=1)
        all_val_feats = torch.cat([val_planes[p] for p in ("hw", "dh", "wd")], dim=1)
        mse_all, r2_all = self._fit_and_eval_probe(
            train_feats=all_train_feats,
            train_targets=train_ds.coords.flatten(1, 2),
            val_feats=all_val_feats,
            val_targets=val_ds.coords.flatten(1, 2),
            steps=probe_steps,
            lr=probe_lr,
        )
        report["mse_all_3d"] = mse_all
        report["r2_all_3d"] = r2_all
        min_std = min(report["std_hw"], report["std_dh"], report["std_wd"])
        asymmetric_drop = (r2_hw - min(r2_dh, r2_wd)) > 0.35
        vertical_failed = (r2_hw > 0.5) and (r2_dh < 0.25 or r2_wd < 0.25)
        report["vertical_collapse_detected"] = bool(asymmetric_drop or vertical_failed)
        # Initial LayerNorm plane token std is ~0.04; dropping below 5e-3 signals representation collapse.
        report["representation_collapse_detected"] = bool(min_std < 5e-3)
        if tb_logger is not None:
            tb_logger.log_scalars(
                step=jepa_steps,
                metrics={
                    f"eval/{k}": float(v)
                    for k, v in report.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                },
            )
            tb_logger.close()
        return report
