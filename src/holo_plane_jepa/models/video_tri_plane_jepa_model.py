"""4D Video Holo-JEPA combining BEVFormer-style TPV temporal attention and V-JEPA future prediction."""

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.nn.plane_dropout import PlaneDropout
from holo_plane_jepa.nn.tpv_temporal_attention import TpvTemporalSelfAttention
from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import BACKBONES, LOSSES, MODELS, PREDICTORS, VIEW_LIFTERS


@MODELS.register_module()
class VideoTriPlaneJepaModel(nn.Module):
    """4D Video TPV-JEPA with recurrent TPV temporal memory and Sinkhorn future prediction."""

    PLANE_IDS = {"hw": 0, "dh": 1, "wd": 2}
    VALID_MATCHER_MODES = ("signed", "wta", "pairwise")

    def __init__(
        self,
        backbone: dict[str, Any],
        view_lifter: dict[str, Any],
        predictor: dict[str, Any],
        context_frames: int = 3,
        plane_drop_prob: float = 1.0,
        plane_drop_min: int = 1,
        plane_drop_max: int = 2,
        plane_drop_weights: tuple[float, float, float] = (0.5, 0.25, 0.25),
        use_ema: bool = True,
        ema_momentum: float = 0.99,
        similarity_align_mode: str = "soft_kl",
        similarity_temp: float = 0.1,
        align_weight: float = 1.0,
        matcher_mode: str = "wta",
        wta_cfg: dict[str, Any] | None = None,
        matcher_cfg: dict[str, Any] | None = None,
        temporal_heads: int = 8,
    ) -> None:
        super().__init__()
        if context_frames <= 0:
            raise ValueError(f"context_frames must be positive, got {context_frames}.")
        if matcher_mode not in self.VALID_MATCHER_MODES:
            raise ValueError(f"Invalid matcher_mode: {matcher_mode!r}.")

        self.context_frames = context_frames
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum
        self.similarity_align_mode = similarity_align_mode
        self.similarity_temp = similarity_temp
        self.align_weight = align_weight
        self.matcher_mode = matcher_mode

        self.backbone = build_from_cfg(backbone, BACKBONES)
        self.view_lifter = build_from_cfg(view_lifter, VIEW_LIFTERS)
        d = self.backbone.embed_dim

        # BEVFormer-style Temporal Self-Attention specialized per TPV plane (HW, DH, WD).
        self.temporal_attn_hw = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)
        self.temporal_attn_dh = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)
        self.temporal_attn_wd = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)

        self.plane_dropout = PlaneDropout(
            embed_dim=d,
            drop_prob=plane_drop_prob,
            min_drop=plane_drop_min,
            max_drop=plane_drop_max,
            plane_probs=tuple(plane_drop_weights),
        )

        self.predictor_hw = build_from_cfg(predictor, PREDICTORS)
        self.predictor_dh = build_from_cfg(predictor, PREDICTORS)
        self.predictor_wd = build_from_cfg(predictor, PREDICTORS)

        if matcher_mode == "wta":
            self.wta_loss = build_from_cfg(wta_cfg or {"type": "RelaxedWtaLoss", "epsilon": 0.05, "beta": 1.0}, LOSSES)
        elif matcher_mode == "signed":
            cfg_m = matcher_cfg or {"type": "DifferentiableSignedMatcher", "emb_dim": d, "hidden_dim": 128}
            self.matcher_hw = build_from_cfg(cfg_m, LOSSES)
            self.matcher_dh = build_from_cfg(cfg_m, LOSSES)
            self.matcher_wd = build_from_cfg(cfg_m, LOSSES)

        self.target_backbone = deepcopy(self.backbone)
        self.target_view_lifter = deepcopy(self.view_lifter)
        for mod in (self.target_backbone, self.target_view_lifter):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    @staticmethod
    def _encode_video_tpv(
        backbone: nn.Module,
        view_lifter: nn.Module,
        video_clips: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Lift ``(B, T, N_cam, C, H, W)`` into per-frame tri-planes ``(B, T, N_p, D)``."""
        b, t_len, n_cam, c, h, w = video_clips.shape  # (B, T, N_cam, C, H, W)
        flat_imgs = video_clips.reshape(b * t_len * n_cam, c, h, w)  # (B*T*N_cam, C, H, W)
        cam_tok = backbone(flat_imgs).reshape(b * t_len, n_cam, -1, backbone.embed_dim)  # (B*T, N_cam, N_img, D)
        lifted = view_lifter(cam_tok)  # dict of (B*T, N_p, D)
        return {name: feat.reshape(b, t_len, -1, backbone.embed_dim) for name, feat in lifted.items()}

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update target backbone and view lifter via EMA or direct sync."""
        m = momentum if momentum is not None else (self.ema_momentum if self.use_ema else 0.0)
        for on_mod, tgt_mod in ((self.backbone, self.target_backbone), (self.view_lifter, self.target_view_lifter)):
            for on_p, tgt_p in zip(on_mod.parameters(), tgt_mod.parameters(), strict=True):
                tgt_p.data.mul_(m).add_(on_p.data, alpha=1.0 - m)

    def forward(
        self,
        video_clips: torch.Tensor,
        forced_dropped_planes: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Encode context frames with TPV temporal memory and predict future TPV latents."""
        if video_clips.ndim != 6:
            raise ValueError(f"Expected 6D video_clips (B, T, N_cam, C, H, W), got {tuple(video_clips.shape)}.")
        b, t_total, _, _, _, _ = video_clips.shape  # (B, T, N_cam, C, H, W)
        if t_total <= self.context_frames:
            raise ValueError(f"Clip length T={t_total} must exceed context_frames={self.context_frames}.")

        device = video_clips.device
        t_ctx = self.context_frames
        t_fut = t_total - t_ctx

        # 1. Lift context frames and apply BEVFormer-style recurrent Temporal Self-Attention.
        ctx_raw = self._encode_video_tpv(self.backbone, self.view_lifter, video_clips[:, :t_ctx])  # (B, T_ctx, N_p, D)
        mem_planes = {
            "hw": self.temporal_attn_hw.forward_sequence(ctx_raw["hw"]),  # (B, T_ctx, N_hw, D)
            "dh": self.temporal_attn_dh.forward_sequence(ctx_raw["dh"]),  # (B, T_ctx, N_dh, D)
            "wd": self.temporal_attn_wd.forward_sequence(ctx_raw["wd"]),  # (B, T_ctx, N_wd, D)
        }

        # 2. Apply PlaneDropout across flattened time-space context so vertical planes remain active.
        flat_ctx = {name: feat.flatten(1, 2) for name, feat in mem_planes.items()}  # (B, T_ctx*N_p, D)
        dropped_ctx, dropped_names = self.plane_dropout(flat_ctx, forced_dropped=forced_dropped_planes)
        surviving = tuple(name for name in ("hw", "dh", "wd") if name not in dropped_names)

        ctx_toks, ctx_planes, ctx_pos, ctx_times = [], [], [], []
        for name in surviving:
            n_p = mem_planes[name].shape[2]
            ctx_toks.append(dropped_ctx[name])  # (B, T_ctx * N_p, D)
            ctx_planes.append(torch.full((b, t_ctx * n_p), self.PLANE_IDS[name], dtype=torch.long, device=device))
            pos_1f = torch.arange(n_p, device=device).unsqueeze(0).expand(b, -1)  # (B, N_p)
            ctx_pos.append(pos_1f.repeat(1, t_ctx))  # (B, T_ctx * N_p)
            t_ids = torch.arange(t_ctx, device=device).repeat_interleave(n_p).unsqueeze(0).expand(b, -1)  # (B, T_ctx * N_p)
            ctx_times.append(t_ids)

        cross_ctx = torch.cat(ctx_toks, dim=1)  # (B, N_ctx_total, D)
        cross_plane_ids = torch.cat(ctx_planes, dim=1)  # (B, N_ctx_total)
        cross_pos_ids = torch.cat(ctx_pos, dim=1)  # (B, N_ctx_total)
        cross_time_ids = torch.cat(ctx_times, dim=1)  # (B, N_ctx_total)

        # 3. Encode unmasked future frames via frozen EMA target branch.
        with torch.no_grad():
            tgt_raw = self._encode_video_tpv(self.target_backbone, self.target_view_lifter, video_clips[:, t_ctx:])
            tgt_planes = {
                name: F.layer_norm(feat.flatten(1, 2), (feat.shape[-1],))  # (B, T_fut * N_p, D)
                for name, feat in tgt_raw.items()
            }

        # 4. Predict future TPV latents per plane with temporal_embed + Sinkhorn routing.
        total_loss = torch.zeros((), device=device)
        total_align = torch.zeros((), device=device)
        outputs: dict[str, Any] = {
            "dropped_planes": dropped_names,
            "surviving_planes": surviving,
            "lifted_context_planes": {name: feat[:, -1].detach() for name, feat in mem_planes.items()},
        }

        for name in ("hw", "dh", "wd"):
            n_p = mem_planes[name].shape[2]
            tgt_pos_ids = torch.arange(n_p, device=device).unsqueeze(0).expand(b, -1).repeat(1, t_fut)  # (B, T_fut*N_p)
            tgt_time_ids = (
                torch.arange(t_ctx, t_total, device=device).repeat_interleave(n_p).unsqueeze(0).expand(b, -1)
            )  # (B, T_fut*N_p)
            predictor = getattr(self, f"predictor_{name}")
            pred_out = predictor(
                context_tokens=cross_ctx,
                context_plane_ids=cross_plane_ids,
                context_pos_ids=cross_pos_ids,
                target_plane_id=self.PLANE_IDS[name],
                target_pos_ids=tgt_pos_ids,
                return_details=True,
                context_time_ids=cross_time_ids,
                target_time_ids=tgt_time_ids,
            )
            pred_modes = pred_out["mode_preds"]  # (B, M, T_fut*N_p, D)
            token_probs = pred_out.get("token_probs", pred_out["router_probs"])  # (B, T_fut*N_p, M)
            tgt_feat = tgt_planes[name]  # (B, T_fut*N_p, D)

            if self.matcher_mode == "wta":
                plane_loss = self.wta_loss(pred_modes, tgt_feat)["loss"]
            elif self.matcher_mode == "signed":
                matcher = getattr(self, f"matcher_{name}")
                plane_loss = matcher(
                    e_pred=pred_modes,
                    p_pred=pred_out["router_probs"],
                    e_targ=tgt_feat.unsqueeze(1),
                    p_targ=torch.ones((b, 1), device=device),
                )["loss"]
            else:
                plane_loss = F.smooth_l1_loss(pred_modes, tgt_feat.unsqueeze(1).expand_as(pred_modes))

            # Align per-token probabilities to cosine similarity with future target.
            sim = F.cosine_similarity(pred_modes, tgt_feat.unsqueeze(1).expand_as(pred_modes), dim=-1).permute(0, 2, 1)
            flat_probs = token_probs.reshape(-1, token_probs.shape[-1])
            sim_dist = torch.softmax(sim.detach().reshape(-1, sim.shape[-1]) / self.similarity_temp, dim=-1)
            align_loss = F.kl_div(torch.log(flat_probs + 1e-8), sim_dist, reduction="batchmean")

            outputs[f"pred_{name}"] = pred_modes
            outputs[f"target_{name}"] = tgt_feat
            outputs[f"token_probs_{name}"] = token_probs
            outputs[f"loss_{name}"] = plane_loss
            total_loss = total_loss + plane_loss
            total_align = total_align + align_loss

        outputs["loss_align"] = total_align / 3.0
        outputs["loss"] = (total_loss / 3.0) + self.align_weight * outputs["loss_align"]
        return outputs
