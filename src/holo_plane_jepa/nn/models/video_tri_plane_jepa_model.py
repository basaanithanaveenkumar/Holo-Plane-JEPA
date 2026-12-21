"""4D Video Holo-JEPA combining BEVFormer-style TPV temporal attention and future prediction."""

from copy import deepcopy
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import BLOCKS, LOSSES, MODELS
from holo_plane_jepa.nn.blocks.encoders.tpv_temporal_self_attention import (
    TpvTemporalSelfAttention,
)
from holo_plane_jepa.nn.layers.regularization.plane_dropout import PlaneDropout


@MODELS.register()
class VideoTriPlaneJepaModel(nn.Module):
    """4D Video TPV-JEPA with recurrent TPV temporal memory and Sinkhorn future prediction."""

    PLANE_IDS: ClassVar[dict[str, int]] = {"hw": 0, "dh": 1, "wd": 2}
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
        if not 0.0 <= ema_momentum <= 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1], got {ema_momentum}.")
        if matcher_mode not in self.VALID_MATCHER_MODES:
            raise ValueError(f"Invalid matcher_mode: {matcher_mode!r}.")

        self.context_frames = context_frames
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum
        self.similarity_align_mode = similarity_align_mode
        self.similarity_temp = similarity_temp
        self.align_weight = align_weight
        self.matcher_mode = matcher_mode

        self.backbone = build_from_cfg(backbone, BLOCKS)
        self.view_lifter = build_from_cfg(view_lifter, BLOCKS)
        d = self.backbone.embed_dim

        self.temporal_attn_hw = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)
        self.temporal_attn_dh = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)
        self.temporal_attn_wd = TpvTemporalSelfAttention(embed_dim=d, num_heads=temporal_heads)
        self.plane_dropout = PlaneDropout(
            embed_dim=d,
            drop_prob=plane_drop_prob,
            min_drop=plane_drop_min,
            max_drop=plane_drop_max,
            plane_probs=(plane_drop_weights[0], plane_drop_weights[1], plane_drop_weights[2]),
        )
        self.predictor_hw = build_from_cfg(predictor, BLOCKS)
        self.predictor_dh = build_from_cfg(predictor, BLOCKS)
        self.predictor_wd = build_from_cfg(predictor, BLOCKS)

        if matcher_mode == "wta":
            self.wta_loss = build_from_cfg(
                wta_cfg or {"type": "RelaxedWtaLoss", "epsilon": 0.05, "beta": 1.0}, LOSSES
            )
        elif matcher_mode == "signed":
            cfg_m = matcher_cfg or {"type": "DifferentiableSignedMatcher", "emb_dim": d, "hidden_dim": 128}
            self.matcher_hw = build_from_cfg(cfg_m, LOSSES)
            self.matcher_dh = build_from_cfg(cfg_m, LOSSES)
            self.matcher_wd = build_from_cfg(cfg_m, LOSSES)

        self.target_backbone = deepcopy(self.backbone)
        self.target_view_lifter = deepcopy(self.view_lifter)
        for mod in (self.target_backbone, self.target_view_lifter):
            for param in mod.parameters():
                param.requires_grad_(False)
            mod.eval()

    @staticmethod
    def _encode_video_tpv(backbone: nn.Module, view_lifter: nn.Module, video_clips: Tensor) -> dict[str, Tensor]:
        b, t_len, n_cam, c, h, w = video_clips.shape  # (B, T, N_cam, C, H, W)
        flat_imgs = video_clips.reshape(b * t_len * n_cam, c, h, w)  # (B*T*N_cam, C, H, W)
        cam_tok = backbone(flat_imgs).reshape(b * t_len, n_cam, -1, backbone.embed_dim)
        lifted = view_lifter(cam_tok)  # dict of (B*T, N_p, D)
        return {n: f.reshape(b, t_len, -1, backbone.embed_dim) for n, f in lifted.items()}

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update target backbone and view lifter via EMA or direct sync."""
        m = momentum if momentum is not None else (self.ema_momentum if self.use_ema else 0.0)
        for on_mod, tgt_mod in ((self.backbone, self.target_backbone), (self.view_lifter, self.target_view_lifter)):
            for on_p, tgt_p in zip(on_mod.parameters(), tgt_mod.parameters(), strict=True):
                tgt_p.data.mul_(m).add_(on_p.data, alpha=1.0 - m)

    def _build_temporal_context(
        self,
        mem_planes: dict[str, Tensor],
        dropped_ctx: dict[str, Tensor],
        surviving: tuple[str, ...],
        b: int,
        t_ctx: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        toks, pids, pos, times = [], [], [], []
        for name in surviving:
            n_p = mem_planes[name].shape[2]
            toks.append(dropped_ctx[name])  # (B, T_ctx * N_p, D)
            pids.append(torch.full((b, t_ctx * n_p), self.PLANE_IDS[name], dtype=torch.long, device=device))
            pos.append(torch.arange(n_p, device=device).unsqueeze(0).expand(b, -1).repeat(1, t_ctx))
            times.append(torch.arange(t_ctx, device=device).repeat_interleave(n_p).unsqueeze(0).expand(b, -1))
        return torch.cat(toks, dim=1), torch.cat(pids, dim=1), torch.cat(pos, dim=1), torch.cat(times, dim=1)

    def _compute_plane_loss(self, name: str, pred_out: dict[str, Tensor], tgt_feat: Tensor) -> tuple[Tensor, Tensor]:
        pred_modes = pred_out["mode_preds"]  # (B, M, T_fut*N_p, D)
        token_probs = pred_out.get("token_probs", pred_out["router_probs"])
        b, device = pred_modes.shape[0], pred_modes.device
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

        sim = F.cosine_similarity(pred_modes, tgt_feat.unsqueeze(1).expand_as(pred_modes), dim=-1).permute(0, 2, 1)
        flat_probs = token_probs.reshape(-1, token_probs.shape[-1])
        sim_dist = torch.softmax(sim.detach().reshape(-1, sim.shape[-1]) / self.similarity_temp, dim=-1)
        align_loss = F.kl_div(torch.log(flat_probs + 1e-8), sim_dist, reduction="batchmean")
        return plane_loss, align_loss

    def forward(
        self,
        video_clips: Tensor,
        forced_dropped_planes: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Encode context frames with TPV temporal memory and predict future TPV latents."""
        if video_clips.ndim != 6:
            raise ValueError(f"Expected 6D video_clips (B, T, N_cam, C, H, W), got {tuple(video_clips.shape)}.")
        b, t_total = video_clips.shape[:2]  # (B, T, N_cam, C, H, W)
        if t_total <= self.context_frames:
            raise ValueError(f"Clip length T={t_total} must exceed context_frames={self.context_frames}.")
        device, t_ctx, t_fut = video_clips.device, self.context_frames, t_total - self.context_frames

        # Step 1: lift context frames and apply recurrent TPV Temporal Self-Attention.
        ctx_raw = self._encode_video_tpv(self.backbone, self.view_lifter, video_clips[:, :t_ctx])  # dict of (B, T_ctx, N_p, D)
        mem_planes = {n: getattr(self, f"temporal_attn_{n}").forward_sequence(ctx_raw[n]) for n in ("hw", "dh", "wd")}  # dict of (B, T_ctx, N_p, D)

        # Step 2: apply PlaneDropout and build multi-frame cross-plane context tensors.
        flat_ctx = {n: f.flatten(1, 2) for n, f in mem_planes.items()}  # dict of (B, T_ctx*N_p, D)
        dropped_ctx, dropped_names = self.plane_dropout(flat_ctx, forced_dropped=forced_dropped_planes)
        surviving = tuple(n for n in ("hw", "dh", "wd") if n not in dropped_names)
        cross_ctx, cross_pids, cross_pos, cross_times = self._build_temporal_context(
            mem_planes, dropped_ctx, surviving, b, t_ctx, device
        )  # (B, N_ctx, D), (B, N_ctx), (B, N_ctx), (B, N_ctx)

        # Step 3: encode unmasked future frames via frozen EMA target branch.
        with torch.no_grad():
            tgt_raw = self._encode_video_tpv(self.target_backbone, self.target_view_lifter, video_clips[:, t_ctx:])  # dict of (B, T_fut, N_p, D)
            tgt_planes = {n: F.layer_norm(f.flatten(1, 2), (f.shape[-1],)) for n, f in tgt_raw.items()}  # dict of (B, T_fut*N_p, D)

        # Step 4: predict future TPV latents per plane and compute total loss.
        total_loss, total_align = torch.zeros((), device=device), torch.zeros((), device=device)  # scalar (), scalar ()
        outputs: dict[str, Any] = {
            "dropped_planes": dropped_names,
            "surviving_planes": surviving,
            "lifted_context_planes": {n: f[:, -1].detach() for n, f in mem_planes.items()},  # dict of (B, N_p, D)
        }
        for name in ("hw", "dh", "wd"):
            n_p = mem_planes[name].shape[2]
            tgt_pos = torch.arange(n_p, device=device).unsqueeze(0).expand(b, -1).repeat(1, t_fut)  # (B, T_fut*N_p)
            tgt_times = torch.arange(t_ctx, t_total, device=device).repeat_interleave(n_p).unsqueeze(0).expand(b, -1)  # (B, T_fut*N_p)
            pred_out = getattr(self, f"predictor_{name}")(
                context_tokens=cross_ctx, context_plane_ids=cross_pids, context_pos_ids=cross_pos,
                target_plane_id=self.PLANE_IDS[name], target_pos_ids=tgt_pos, return_details=True,
                context_time_ids=cross_times, target_time_ids=tgt_times,
            )  # dict with mode_preds (B, M, T_fut*N_p, D)
            plane_loss, align_loss = self._compute_plane_loss(name, pred_out, tgt_planes[name])  # scalar (), scalar ()
            outputs[f"pred_{name}"], outputs[f"target_{name}"] = pred_out["mode_preds"], tgt_planes[name]
            outputs[f"token_probs_{name}"] = pred_out.get("token_probs", pred_out["router_probs"])
            outputs[f"loss_{name}"] = plane_loss
            total_loss, total_align = total_loss + plane_loss, total_align + align_loss

        outputs["loss_align"] = total_align / 3.0  # scalar ()
        outputs["loss"] = (total_loss / 3.0) + self.align_weight * outputs["loss_align"]  # scalar ()
        return outputs
