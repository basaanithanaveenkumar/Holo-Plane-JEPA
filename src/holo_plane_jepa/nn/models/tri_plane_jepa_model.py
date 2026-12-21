"""Tri-Plane JEPA model with DifferentiableSignedMatcher, candidate routers, and per-plane SIGReg."""

from copy import deepcopy
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import BLOCKS, LOSSES, MODELS
from holo_plane_jepa.losses.composite.tri_plane_jepa_loss import TriPlaneJepaLoss
from holo_plane_jepa.nn.layers.regularization.learned_gaussian_noise import (
    LearnedGaussianNoise,
)
from holo_plane_jepa.nn.layers.regularization.plane_dropout import PlaneDropout


@MODELS.register()
class TriPlaneJepaModel(nn.Module):
    """Physical AI 3D TPV-JEPA world model with multi-mode candidate matching and SIGReg."""

    PLANE_IDS: ClassVar[dict[str, int]] = {"hw": 0, "dh": 1, "wd": 2}
    VALID_ALIGN_MODES = ("none", "soft_kl", "top1_mse")
    VALID_MATCHER_MODES = ("signed", "pairwise", "wta")

    def __init__(
        self,
        backbone: dict[str, Any],
        view_lifter: dict[str, Any],
        predictor: dict[str, Any],
        mask_ratio: float = 0.5,
        plane_drop_prob: float = 1.0,
        plane_drop_min: int = 1,
        plane_drop_max: int = 2,
        plane_drop_weights: tuple[float, float, float] = (0.5, 0.25, 0.25),
        use_ema: bool = True,
        ema_momentum: float = 0.996,
        similarity_align_mode: str = "soft_kl",
        similarity_temp: float = 0.1,
        align_weight: float = 1.0,
        balance_loss_weight: float = 0.0,
        matcher_mode: str = "signed",
        matcher_cfg: dict[str, Any] | None = None,
        wta_cfg: dict[str, Any] | None = None,
        sigreg_weight: float = 0.0,
        sigreg_cfg: dict[str, Any] | None = None,
        mode_diversity_weight: float = 0.0,
        mode_diversity_cfg: dict[str, Any] | None = None,
        infomax_loss_weight: float = 0.0,
        embed_noise_enabled: bool = False,
        embed_noise_min_std: float = 0.0,
        target_router_enabled: bool = False,
    ) -> None:
        super().__init__()
        self._validate_args(mask_ratio, ema_momentum, similarity_align_mode, matcher_mode)
        self.mask_ratio = mask_ratio
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum
        self.similarity_align_mode = similarity_align_mode
        self.similarity_temp = similarity_temp
        self.align_weight = align_weight
        self.balance_loss_weight = balance_loss_weight
        self.matcher_mode = matcher_mode
        self.sigreg_weight = sigreg_weight
        self.mode_diversity_weight = mode_diversity_weight
        self.infomax_loss_weight = infomax_loss_weight
        self.target_router_enabled = target_router_enabled

        self.backbone = build_from_cfg(backbone, BLOCKS)
        self.view_lifter = build_from_cfg(view_lifter, BLOCKS)
        d = self.backbone.embed_dim
        self.embed_noise = LearnedGaussianNoise(d, enabled=embed_noise_enabled, min_std=embed_noise_min_std)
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
        self._init_losses(d, matcher_mode, matcher_cfg, wta_cfg, sigreg_weight, sigreg_cfg, mode_diversity_weight, mode_diversity_cfg)
        self.loss_fn = TriPlaneJepaLoss(
            matcher_mode=matcher_mode,
            similarity_align_mode=similarity_align_mode,
            similarity_temp=similarity_temp,
            align_weight=align_weight,
            balance_loss_weight=balance_loss_weight,
            sigreg_weight=sigreg_weight,
            mode_diversity_weight=mode_diversity_weight,
            infomax_loss_weight=infomax_loss_weight,
        )
        self._init_target_branch(target_router_enabled)

    @classmethod
    def _validate_args(cls, mask_ratio: float, ema_momentum: float, align_mode: str, matcher_mode: str) -> None:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}.")
        if not 0.0 <= ema_momentum <= 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1], got {ema_momentum}.")
        if align_mode not in cls.VALID_ALIGN_MODES:
            raise ValueError(f"Invalid similarity_align_mode: {align_mode!r}.")
        if matcher_mode not in cls.VALID_MATCHER_MODES:
            raise ValueError(f"Invalid matcher_mode: {matcher_mode!r}.")

    def _init_losses(
        self,
        embed_dim: int,
        matcher_mode: str,
        matcher_cfg: dict[str, Any] | None,
        wta_cfg: dict[str, Any] | None,
        sigreg_weight: float,
        sigreg_cfg: dict[str, Any] | None,
        mode_diversity_weight: float,
        mode_diversity_cfg: dict[str, Any] | None,
    ) -> None:
        if matcher_mode == "signed" and hasattr(self.predictor_hw, "num_modes"):
            cfg_m = matcher_cfg or {"type": "DifferentiableSignedMatcher", "emb_dim": embed_dim, "hidden_dim": 128, "prob_weight": 1.0, "tau": 1.0}
            self.matcher_hw = build_from_cfg(cfg_m, LOSSES)
            self.matcher_dh = build_from_cfg(cfg_m, LOSSES)
            self.matcher_wd = build_from_cfg(cfg_m, LOSSES)
        elif matcher_mode == "wta":
            self.wta_loss = build_from_cfg(wta_cfg or {"type": "RelaxedWtaLoss", "epsilon": 0.05, "beta": 1.0}, LOSSES)
        self.sigreg = build_from_cfg(sigreg_cfg or {"type": "SigRegLoss", "num_slices": 64, "num_knots": 17}, LOSSES) if sigreg_weight > 0.0 else None
        self.mode_diversity = build_from_cfg(mode_diversity_cfg or {"type": "ModeDiversityLoss"}, LOSSES) if mode_diversity_weight > 0.0 else None

    def _init_target_branch(self, target_router_enabled: bool) -> None:
        self.target_backbone = deepcopy(self.backbone)
        self.target_view_lifter = deepcopy(self.view_lifter)
        self.target_embed_noise = deepcopy(self.embed_noise)
        frozen: list[nn.Module] = [self.target_backbone, self.target_view_lifter, self.target_embed_noise]
        if target_router_enabled:
            self.target_predictor_hw = deepcopy(self.predictor_hw)
            self.target_predictor_dh = deepcopy(self.predictor_dh)
            self.target_predictor_wd = deepcopy(self.predictor_wd)
            frozen.extend([self.target_predictor_hw, self.target_predictor_dh, self.target_predictor_wd])
        for mod in frozen:
            for param in mod.parameters():
                param.requires_grad_(False)
            mod.eval()

    @staticmethod
    def _encode_cameras(backbone: nn.Module, multi_cam_images: Tensor) -> Tensor:
        b, n_cam = multi_cam_images.shape[:2]  # (B, N_cam, C, H, W)
        return backbone(multi_cam_images.flatten(0, 1)).unflatten(0, (b, n_cam))  # (B, N_cam, N_img, D)

    def _sample_plane_split(self, batch_size: int, num_tokens: int, device: torch.device) -> tuple[Tensor, Tensor]:
        num_masked = max(1, min(num_tokens - 1, round(num_tokens * self.mask_ratio)))
        num_ctx = num_tokens - num_masked
        perm = torch.argsort(torch.rand(batch_size, num_tokens, device=device), dim=1)  # (B, N_p)
        return perm[:, :num_ctx].sort(dim=1).values, perm[:, num_ctx:].sort(dim=1).values

    @staticmethod
    def _gather_tokens(tokens: Tensor, indices: Tensor) -> Tensor:
        return torch.gather(tokens, dim=1, index=indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))

    def _assemble_cross_plane_context(
        self,
        planes: dict[str, Tensor],
        context_indices: dict[str, Tensor],
        device: torch.device,
        active_planes: tuple[str, ...] = ("hw", "dh", "wd"),
    ) -> tuple[Tensor, Tensor, Tensor]:
        toks, pids, pos = [], [], []
        for name in active_planes:
            ctx_idx = context_indices[name]  # (B, N_ctx_p)
            toks.append(self._gather_tokens(planes[name], ctx_idx))  # (B, N_ctx_p, D)
            pids.append(torch.full(ctx_idx.shape, self.PLANE_IDS[name], dtype=torch.long, device=device))
            pos.append(ctx_idx)
        return torch.cat(toks, dim=1), torch.cat(pids, dim=1), torch.cat(pos, dim=1)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update frozen target modules via EMA (``use_ema=True``) or direct sync."""
        m = momentum if momentum is not None else (self.ema_momentum if self.use_ema else 0.0)
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.backbone, self.target_backbone),
            (self.view_lifter, self.target_view_lifter),
            (self.embed_noise, self.target_embed_noise),
        ]
        if self.target_router_enabled:
            pairs.extend([(self.predictor_hw, self.target_predictor_hw), (self.predictor_dh, self.target_predictor_dh), (self.predictor_wd, self.target_predictor_wd)])
        for on_mod, tgt_mod in pairs:
            for on_p, tgt_p in zip(on_mod.parameters(), tgt_mod.parameters(), strict=True):
                tgt_p.data.mul_(m).add_(on_p.data, alpha=1.0 - m)

    @torch.no_grad()
    def _encode_target_branch(
        self,
        multi_cam_images: Tensor,
        context_indices: dict[str, Tensor],
        target_indices: dict[str, Tensor],
        outputs: dict[str, Any],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        device = multi_cam_images.device
        tgt_planes = self.target_view_lifter(self._encode_cameras(self.target_backbone, multi_cam_images))
        self.target_embed_noise.train(self.training)
        tgt_planes = {n: self.target_embed_noise(f)[0] for n, f in tgt_planes.items()}
        tgt_raw = {n: F.layer_norm(self._gather_tokens(tgt_planes[n], target_indices[n]), (tgt_planes[n].shape[-1],)) for n in ("hw", "dh", "wd")}
        tgt_latents: dict[str, Tensor] = {}
        tgt_probs: dict[str, Tensor] = {}
        if self.target_router_enabled:
            t_ctx, t_pids, t_pos = self._assemble_cross_plane_context(tgt_planes, context_indices, device)
            for n in ("hw", "dh", "wd"):
                tp = getattr(self, f"target_predictor_{n}")
                if hasattr(tp, "router"):
                    tp.router.train(self.training)
                    tout = tp(context_tokens=t_ctx, context_plane_ids=t_pids, context_pos_ids=t_pos, target_plane_id=self.PLANE_IDS[n], target_pos_ids=target_indices[n], return_details=True)
                    raw_tgt, tgt_probs[n] = tout["mode_preds"], tout["router_probs"]
                    outputs[f"target_router_probs_{n}"] = tout["router_probs"]
                else:
                    raw_tgt = tp(context_tokens=t_ctx, context_plane_ids=t_pids, context_pos_ids=t_pos, target_plane_id=self.PLANE_IDS[n], target_pos_ids=target_indices[n])
                tgt_latents[n] = F.layer_norm(raw_tgt, (raw_tgt.shape[-1],))
        else:
            tgt_latents = dict(tgt_raw)
        return tgt_latents, tgt_probs, tgt_raw

    def forward(
        self,
        multi_cam_images: Tensor,
        fixed_split: tuple[Tensor, Tensor] | None = None,
        forced_dropped_planes: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Lift multi-camera views, predict masked tri-plane latents, and return loss dict."""
        b, device = multi_cam_images.shape[0], multi_cam_images.device
        # Step 1: encode views, lift to HW/DH/WD, compute SIGReg, add noise, apply PlaneDropout.
        cam_tokens = self._encode_cameras(self.backbone, multi_cam_images)  # (B, N_cam, N_img, D)
        online_planes = self.view_lifter(cam_tokens)  # dict of (B, N_p, D)
        loss_sigreg = (
            self.sigreg(online_planes["hw"]) + self.sigreg(online_planes["dh"]) + self.sigreg(online_planes["wd"])
        ) if self.sigreg is not None else torch.zeros((), device=device)  # scalar ()
        noisy_planes, noise_stds = {}, []
        for name, feat in online_planes.items():
            noisy_planes[name], mean_std = self.embed_noise(feat)  # (B, N_p, D), scalar ()
            noise_stds.append(mean_std)
        dropped_dict, dropped_names = self.plane_dropout(noisy_planes, forced_dropped=forced_dropped_planes)
        surviving = tuple(n for n in ("hw", "dh", "wd") if n not in dropped_names)

        # Step 2: sample masked splits and assemble cross-plane context from surviving planes.
        ctx_idx_map, tgt_idx_map = {}, {}
        for name in ("hw", "dh", "wd"):
            ctx_idx_map[name], tgt_idx_map[name] = (
                (fixed_split[0].to(device), fixed_split[1].to(device))
                if fixed_split is not None
                else self._sample_plane_split(b, dropped_dict[name].shape[1], device)
            )  # (B, N_ctx_p), (B, N_tgt_p)
        cross_ctx, cross_pids, cross_pos = self._assemble_cross_plane_context(
            dropped_dict, ctx_idx_map, device, active_planes=surviving
        )  # (B, N_ctx, D), (B, N_ctx), (B, N_ctx)

        # Step 3: run frozen target branch and 3 online cross-plane predictors.
        outputs: dict[str, Any] = {
            "dropped_planes": dropped_names,
            "surviving_planes": surviving,
            "embed_noise_std": sum(noise_stds) / 3.0,  # scalar ()
            "loss_sigreg": loss_sigreg,
            "lifted_planes": {n: f.detach() for n, f in online_planes.items()},
            "target_indices": tgt_idx_map,
        }
        tgt_latents, tgt_probs, tgt_raw = self._encode_target_branch(multi_cam_images, ctx_idx_map, tgt_idx_map, outputs)
        plane_preds: dict[str, Any] = {}
        for name in ("hw", "dh", "wd"):
            pred = getattr(self, f"predictor_{name}")
            kw = {
                "context_tokens": cross_ctx,
                "context_plane_ids": cross_pids,
                "context_pos_ids": cross_pos,
                "target_plane_id": self.PLANE_IDS[name],
                "target_pos_ids": tgt_idx_map[name],
            }
            plane_preds[name] = pred(**kw, return_details=True) if hasattr(pred, "num_modes") else pred(**kw)  # (B, [M,] N_tgt_p, D)

        # Step 4: aggregate matching, alignment, balance, diversity, infomax, and SIGReg losses.
        matchers = {n: getattr(self, f"matcher_{n}") for n in ("hw", "dh", "wd")} if hasattr(self, "matcher_hw") else None
        return self.loss_fn(
            plane_preds=plane_preds,
            tgt_latents_by_plane=tgt_latents,
            tgt_probs_by_plane=tgt_probs,
            tgt_raw_plane_by_plane=tgt_raw,
            loss_sigreg=loss_sigreg,
            outputs=outputs,
            matchers=matchers,
            wta_loss=getattr(self, "wta_loss", None),
            mode_diversity=self.mode_diversity,
        )
