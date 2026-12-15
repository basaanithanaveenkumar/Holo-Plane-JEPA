"""Clean LSS-TPV JEPA world model matching masked latents and orthogonal depth distributions."""

from copy import deepcopy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.nn.plane_dropout import PlaneDropout
from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import BACKBONES, MODELS, PREDICTORS, VIEW_LIFTERS


@MODELS.register_module()
class LssTpvJepaModel(nn.Module):
    """Encodes multi-camera images via ViT + LSS-TPV lifting and matches latent + depth distributions."""

    PLANE_IDS = {"hw": 0, "dh": 1, "wd": 2}

    def __init__(
        self,
        backbone: dict[str, Any],
        view_lifter: dict[str, Any],
        predictor: dict[str, Any],
        mask_ratio: float = 0.5,
        depth_loss_weight: float = 1.0,
        plane_drop_prob: float = 0.0,
        plane_drop_min: int = 1,
        plane_drop_max: int = 1,
        plane_drop_weights: tuple[float, float, float] = (0.5, 0.25, 0.25),
        use_ema: bool = True,
        ema_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}.")
        if not 0.0 <= ema_momentum <= 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1], got {ema_momentum}.")

        self.mask_ratio = mask_ratio
        self.depth_loss_weight = depth_loss_weight
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum

        self.backbone = build_from_cfg(backbone, BACKBONES)
        self.view_lifter = build_from_cfg(view_lifter, VIEW_LIFTERS)
        self.plane_dropout = PlaneDropout(
            embed_dim=self.backbone.embed_dim,
            drop_prob=plane_drop_prob,
            min_drop=plane_drop_min,
            max_drop=plane_drop_max,
            plane_probs=tuple(plane_drop_weights),
        )

        self.predictor_hw = build_from_cfg(predictor, PREDICTORS)
        self.predictor_dh = build_from_cfg(predictor, PREDICTORS)
        self.predictor_wd = build_from_cfg(predictor, PREDICTORS)

        num_axis_bins = self.view_lifter.num_axis_bins
        d = self.backbone.embed_dim
        self.depth_head_hw = nn.Linear(d, num_axis_bins)
        self.depth_head_dh = nn.Linear(d, num_axis_bins)
        self.depth_head_wd = nn.Linear(d, num_axis_bins)

        self.target_backbone = deepcopy(self.backbone)
        self.target_view_lifter = deepcopy(self.view_lifter)
        for mod in (self.target_backbone, self.target_view_lifter):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    def _encode_cameras(self, backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Encode multi-camera images into patch tokens."""
        b, n_cam, _, _, _ = images.shape  # (B, N_cam, C, H, W)
        tokens = backbone(images.flatten(0, 1))  # (B * N_cam, N_img, D)
        return tokens.unflatten(0, (b, n_cam))  # (B, N_cam, N_img, D)

    def _sample_split(self, b: int, n_tok: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Split plane tokens into visible context and masked target indices."""
        n_mask = max(1, min(n_tok - 1, int(round(n_tok * self.mask_ratio))))
        n_ctx = n_tok - n_mask
        perm = torch.argsort(torch.rand(b, n_tok, device=device), dim=1)  # (B, N_p)
        return perm[:, :n_ctx].sort(dim=1).values, perm[:, n_ctx:].sort(dim=1).values

    @staticmethod
    def _gather(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather per-token vectors or depth distributions along dim=1."""
        d = tensor.shape[-1]
        return torch.gather(tensor, dim=1, index=indices.unsqueeze(-1).expand(-1, -1, d))  # (B, N_sel, D)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update target backbone + LSS view lifter via EMA or direct copy."""
        m = momentum if momentum is not None else (self.ema_momentum if self.use_ema else 0.0)
        for on_mod, tgt_mod in (
            (self.backbone, self.target_backbone),
            (self.view_lifter, self.target_view_lifter),
        ):
            for on_p, tgt_p in zip(on_mod.parameters(), tgt_mod.parameters(), strict=True):
                tgt_p.data.mul_(m).add_(on_p.data, alpha=1.0 - m)

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        """Lift online & target views via LSS-TPV and match latent + depth distributions."""
        b = images.shape[0]
        device = images.device

        # 1. Online ViT + LSS-TPV lift/splat, followed by optional plane dropout.
        on_cam = self._encode_cameras(self.backbone, images)  # (B, N_cam, N_img, D)
        on_out = self.view_lifter(on_cam)
        on_planes = {p: on_out[p] for p in ("hw", "dh", "wd")}
        dropped_planes, dropped_names = self.plane_dropout(on_planes)
        surviving = tuple(p for p in ("hw", "dh", "wd") if p not in dropped_names)

        ctx_idx_map: dict[str, torch.Tensor] = {}
        tgt_idx_map: dict[str, torch.Tensor] = {}
        for p in ("hw", "dh", "wd"):
            ctx_idx_map[p], tgt_idx_map[p] = self._sample_split(b, on_planes[p].shape[1], device)

        ctx_tokens = torch.cat([self._gather(dropped_planes[p], ctx_idx_map[p]) for p in surviving], dim=1)  # (B, N_ctx, D)
        ctx_plane_ids = torch.cat(
            [torch.full(ctx_idx_map[p].shape, self.PLANE_IDS[p], dtype=torch.long, device=device) for p in surviving],
            dim=1,
        )  # (B, N_ctx)
        ctx_pos_ids = torch.cat([ctx_idx_map[p] for p in surviving], dim=1)  # (B, N_ctx)

        # 2. Target ViT + LSS-TPV lift/splat (both target features and target depth distributions).
        with torch.no_grad():
            tgt_cam = self._encode_cameras(self.target_backbone, images)  # (B, N_cam, N_img, D)
            tgt_out = self.target_view_lifter(tgt_cam)
            tgt_latents = {
                p: F.layer_norm(self._gather(tgt_out[p], tgt_idx_map[p]), (self.backbone.embed_dim,))
                for p in ("hw", "dh", "wd")
            }
            tgt_depths = {
                p: self._gather(tgt_out[f"depth_{p}"], tgt_idx_map[p])
                for p in ("hw", "dh", "wd")
            }

        # 3. Predict masked plane latents and orthogonal depth distributions per plane.
        outputs: dict[str, Any] = {
            "dropped_planes": dropped_names,
            "cam_depth_probs": on_out["cam_depth_probs"],
        }
        total_latent = torch.zeros((), device=device)
        total_depth = torch.zeros((), device=device)
        denom_ent = math.log(self.view_lifter.num_axis_bins)
        bin_centers = torch.linspace(0.0, 1.0, self.view_lifter.num_axis_bins, device=device)  # (N_bins,)

        for p in ("hw", "dh", "wd"):
            pred_mod = getattr(self, f"predictor_{p}")
            depth_head = getattr(self, f"depth_head_{p}")
            tgt_lat = tgt_latents[p]  # (B, N_tgt, D)
            tgt_dep = tgt_depths[p]  # (B, N_tgt, N_bins)

            if hasattr(pred_mod, "mode_predictors"):
                det = pred_mod(
                    ctx_tokens, ctx_plane_ids, ctx_pos_ids, self.PLANE_IDS[p], tgt_idx_map[p], return_details=True
                )
                mode_preds = det["mode_preds"]  # (B, M, N_tgt, D)
                probs = det["router_probs"]  # (B, M)
                pred_lat = (probs.unsqueeze(-1).unsqueeze(-1) * mode_preds).sum(dim=1)  # (B, N_tgt, D)
                outputs[f"mode_preds_{p}"] = mode_preds
                outputs[f"router_probs_{p}"] = probs
                outputs[f"entropy_{p}"] = det["entropy"]
                outputs[f"active_modes_{p}"] = det["active_modes"]
            else:
                pred_lat = pred_mod(ctx_tokens, ctx_plane_ids, ctx_pos_ids, self.PLANE_IDS[p], tgt_idx_map[p])  # (B, N_tgt, D)

            # Predict orthogonal-axis depth distribution from predicted plane latents.
            pred_dep_logits = depth_head(pred_lat)  # (B, N_tgt, N_bins)
            pred_dep = torch.softmax(pred_dep_logits, dim=-1)  # (B, N_tgt, N_bins)

            lat_loss = F.smooth_l1_loss(pred_lat, tgt_lat)  # scalar ()
            dep_kl = F.kl_div(torch.log(pred_dep + 1e-8), tgt_dep, reduction="batchmean") / float(pred_dep.shape[1])  # scalar ()
            dep_tv = 0.5 * (pred_dep - tgt_dep).abs().sum(dim=-1).mean()  # scalar ()
            exp_pred = (pred_dep * bin_centers).sum(dim=-1)  # (B, N_tgt)
            exp_tgt = (tgt_dep * bin_centers).sum(dim=-1)  # (B, N_tgt)
            dep_mae = (exp_pred - exp_tgt).abs().mean()  # scalar ()

            ent_pred = -(pred_dep * torch.log(pred_dep + 1e-8)).sum(dim=-1).mean() / denom_ent  # scalar ()
            ent_tgt = -(tgt_dep * torch.log(tgt_dep + 1e-8)).sum(dim=-1).mean() / denom_ent  # scalar ()

            total_latent = total_latent + lat_loss
            total_depth = total_depth + dep_kl

            outputs[f"pred_{p}"] = pred_lat
            outputs[f"target_{p}"] = tgt_lat
            outputs[f"pred_depth_{p}"] = pred_dep
            outputs[f"target_depth_{p}"] = tgt_dep
            outputs[f"depth_kl_{p}"] = dep_kl
            outputs[f"depth_tv_{p}"] = dep_tv
            outputs[f"depth_mae_{p}"] = dep_mae
            outputs[f"depth_ent_pred_{p}"] = ent_pred
            outputs[f"depth_ent_tgt_{p}"] = ent_tgt

        outputs["loss_latent"] = total_latent / 3.0  # scalar ()
        outputs["loss_depth"] = total_depth / 3.0  # scalar ()
        outputs["loss"] = outputs["loss_latent"] + self.depth_loss_weight * outputs["loss_depth"]  # scalar ()
        return outputs
