"""Tri-Plane JEPA model with DifferentiableSignedMatcher, candidate routers, and per-plane SIGReg."""

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.nn.learned_gaussian_noise import LearnedGaussianNoise
from holo_plane_jepa.nn.plane_dropout import PlaneDropout
from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import BACKBONES, LOSSES, MODELS, PREDICTORS, VIEW_LIFTERS


@MODELS.register_module()
class TriPlaneJepaModel(nn.Module):
    """Physical AI 3D TPV-JEPA world model with signed compositional candidate matching and SIGReg."""

    PLANE_IDS = {"hw": 0, "dh": 1, "wd": 2}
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
        sadl_weight: float = 0.0,
        sadl_cfg: dict[str, Any] | None = None,
        mode_diversity_weight: float = 0.0,
        mode_diversity_cfg: dict[str, Any] | None = None,
        infomax_loss_weight: float = 0.0,
        embed_noise_enabled: bool = False,
        embed_noise_min_std: float = 0.0,
        target_router_enabled: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}.")
        if not 0.0 <= ema_momentum <= 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1], got {ema_momentum}.")
        if similarity_align_mode not in self.VALID_ALIGN_MODES:
            raise ValueError(f"Invalid similarity_align_mode: {similarity_align_mode!r}.")
        if matcher_mode not in self.VALID_MATCHER_MODES:
            raise ValueError(f"Invalid matcher_mode: {matcher_mode!r}.")

        self.mask_ratio = mask_ratio
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum
        self.similarity_align_mode = similarity_align_mode
        self.similarity_temp = similarity_temp
        self.align_weight = align_weight
        self.balance_loss_weight = balance_loss_weight
        self.matcher_mode = matcher_mode
        self.sigreg_weight = sigreg_weight
        self.sadl_weight = sadl_weight
        self.mode_diversity_weight = mode_diversity_weight
        self.infomax_loss_weight = infomax_loss_weight
        self.target_router_enabled = target_router_enabled

        # Online branch: multi-camera backbone + TPVFormer lifter + optional noise + PlaneDropout.
        self.backbone = build_from_cfg(backbone, BACKBONES)
        self.view_lifter = build_from_cfg(view_lifter, VIEW_LIFTERS)
        self.embed_noise = LearnedGaussianNoise(
            embed_dim=self.backbone.embed_dim,
            enabled=embed_noise_enabled,
            min_std=embed_noise_min_std,
        )
        self.plane_dropout = PlaneDropout(
            embed_dim=self.backbone.embed_dim,
            drop_prob=plane_drop_prob,
            min_drop=plane_drop_min,
            max_drop=plane_drop_max,
            plane_probs=tuple(plane_drop_weights),
        )

        # Three dedicated predictors (standard or multi-mode router) for HW, DH, and WD.
        self.predictor_hw = build_from_cfg(predictor, PREDICTORS)
        self.predictor_dh = build_from_cfg(predictor, PREDICTORS)
        self.predictor_wd = build_from_cfg(predictor, PREDICTORS)

        if matcher_mode == "signed" and hasattr(self.predictor_hw, "num_modes"):
            cfg_match = matcher_cfg or {
                "type": "DifferentiableSignedMatcher",
                "emb_dim": self.backbone.embed_dim,
                "hidden_dim": 128,
                "prob_weight": 1.0,
                "tau": 1.0,
            }
            self.matcher_hw = build_from_cfg(cfg_match, LOSSES)
            self.matcher_dh = build_from_cfg(cfg_match, LOSSES)
            self.matcher_wd = build_from_cfg(cfg_match, LOSSES)
        elif matcher_mode == "wta":
            cfg_wta = wta_cfg or {"type": "RelaxedWtaLoss", "epsilon": 0.05, "beta": 1.0}
            self.wta_loss = build_from_cfg(cfg_wta, LOSSES)

        if sigreg_weight > 0.0:
            cfg_sig = sigreg_cfg or {"type": "SigRegLoss", "num_slices": 64, "num_knots": 17}
            self.sigreg = build_from_cfg(cfg_sig, LOSSES)
        else:
            self.sigreg = None

        if sadl_weight > 0.0:
            cfg_sadl = sadl_cfg or {"type": "SadlLoss", "eps": 1e-6, "ridge": 1e-3}
            self.sadl = build_from_cfg(cfg_sadl, LOSSES)
        else:
            self.sadl = None

        if mode_diversity_weight > 0.0:
            cfg_div = mode_diversity_cfg or {"type": "ModeDiversityLoss"}
            self.mode_diversity = build_from_cfg(cfg_div, LOSSES)
        else:
            self.mode_diversity = None

        # Target branch: frozen copies updated via EMA (use_ema=True) or direct sync (use_ema=False).
        self.target_backbone = deepcopy(self.backbone)
        self.target_view_lifter = deepcopy(self.view_lifter)
        self.target_embed_noise = deepcopy(self.embed_noise)
        frozen_modules: list[nn.Module] = [
            self.target_backbone,
            self.target_view_lifter,
            self.target_embed_noise,
        ]

        if target_router_enabled:
            self.target_predictor_hw = deepcopy(self.predictor_hw)
            self.target_predictor_dh = deepcopy(self.predictor_dh)
            self.target_predictor_wd = deepcopy(self.predictor_wd)
            frozen_modules.extend(
                [self.target_predictor_hw, self.target_predictor_dh, self.target_predictor_wd]
            )

        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad_(False)
            module.eval()

    def _encode_cameras(
        self,
        backbone: nn.Module,
        multi_cam_images: torch.Tensor,
    ) -> torch.Tensor:
        """Run image backbone independently over all cameras in the batch."""
        b, n_cam, c, h, w = multi_cam_images.shape  # (B, N_cam, C, H_img, W_img)
        flat_imgs = multi_cam_images.flatten(0, 1)  # (B * N_cam, C, H_img, W_img)
        cam_tokens = backbone(flat_imgs)  # (B * N_cam, N_img, D)
        cam_tokens = cam_tokens.unflatten(0, (b, n_cam))  # (B, N_cam, N_img, D)
        return cam_tokens  # (B, N_cam, N_img, D)

    def _sample_plane_split(
        self,
        batch_size: int,
        num_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a plane's spatial tokens into visible context and masked target indices."""
        num_masked = max(1, min(num_tokens - 1, int(round(num_tokens * self.mask_ratio))))
        num_ctx = num_tokens - num_masked
        noise = torch.rand(batch_size, num_tokens, device=device)  # (B, N_p)
        perm = torch.argsort(noise, dim=1)  # (B, N_p)
        ctx_idx = perm[:, :num_ctx].sort(dim=1).values  # (B, N_ctx)
        tgt_idx = perm[:, num_ctx:].sort(dim=1).values  # (B, N_tgt)
        return ctx_idx, tgt_idx

    @staticmethod
    def _gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather indexed tokens along sequence dimension 1."""
        d = tokens.shape[-1]  # scalar D
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, d)  # (B, N_sel, D)
        return torch.gather(tokens, dim=1, index=gather_idx)  # (B, N_sel, D)

    def _assemble_cross_plane_context(
        self,
        planes: dict[str, torch.Tensor],
        context_indices: dict[str, torch.Tensor],
        device: torch.device,
        active_planes: tuple[str, ...] = ("hw", "dh", "wd"),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate visible tokens, plane IDs, and positions across 1, 2, or 3 active planes."""
        ctx_tokens_list: list[torch.Tensor] = []
        ctx_plane_ids_list: list[torch.Tensor] = []
        ctx_pos_ids_list: list[torch.Tensor] = []

        for name in active_planes:
            ctx_idx = context_indices[name]  # (B, N_ctx_p)
            ctx_feat = self._gather_tokens(planes[name], ctx_idx)  # (B, N_ctx_p, D)
            ctx_plane_id = torch.full(
                ctx_idx.shape,
                self.PLANE_IDS[name],
                dtype=torch.long,
                device=device,
            )  # (B, N_ctx_p)
            ctx_tokens_list.append(ctx_feat)
            ctx_plane_ids_list.append(ctx_plane_id)
            ctx_pos_ids_list.append(ctx_idx)

        return (
            torch.cat(ctx_tokens_list, dim=1),  # (B, N_ctx_active, D)
            torch.cat(ctx_plane_ids_list, dim=1),  # (B, N_ctx_active)
            torch.cat(ctx_pos_ids_list, dim=1),  # (B, N_ctx_active)
        )

    def _compute_router_alignment(
        self,
        mode_preds: torch.Tensor,
        router_probs: torch.Tensor,
        tgt_modes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align online router probabilities (scene-level or per-token) with target similarity."""
        if router_probs.ndim == 3:
            # Per-token routing: (B, N_tgt, M) aligned against per-token cosine similarity.
            sim = F.cosine_similarity(mode_preds, tgt_modes, dim=-1).permute(0, 2, 1)  # (B, N_tgt, M)
            sim_pct = (sim.detach() + 1.0) * 0.5  # (B, N_tgt, M)
            best_idx = sim.detach().argmax(dim=-1)  # (B, N_tgt)
            flat_probs = router_probs.reshape(-1, router_probs.shape[-1])  # (B * N_tgt, M)
            flat_sim = sim.detach().reshape(-1, sim.shape[-1])  # (B * N_tgt, M)
            flat_best = best_idx.reshape(-1)  # (B * N_tgt,)
            flat_sim_pct = sim_pct.reshape(-1, sim_pct.shape[-1])  # (B * N_tgt, M)

            if self.similarity_align_mode == "soft_kl":
                sim_dist = torch.softmax(flat_sim / self.similarity_temp, dim=-1)  # (B * N_tgt, M)
                align_loss = F.kl_div(torch.log(flat_probs + 1e-8), sim_dist, reduction="batchmean")
            elif self.similarity_align_mode == "top1_mse":
                best_sim_pct = flat_sim_pct.gather(1, flat_best.unsqueeze(-1)).squeeze(-1)
                max_prob = flat_probs.max(dim=-1).values
                align_loss = F.cross_entropy(torch.log(flat_probs + 1e-8), flat_best) + F.mse_loss(
                    max_prob, best_sim_pct
                )
            else:
                align_loss = torch.zeros((), device=mode_preds.device)

            return align_loss, flat_sim_pct.max(dim=-1).values.mean(), flat_probs.max(dim=-1).values.mean()

        sim = F.cosine_similarity(mode_preds, tgt_modes, dim=-1).mean(dim=-1)  # (B, M)
        sim_pct = (sim.detach() + 1.0) * 0.5  # (B, M)
        best_idx = sim.detach().argmax(dim=-1)  # (B,)

        if self.similarity_align_mode == "soft_kl":
            sim_dist = torch.softmax(sim.detach() / self.similarity_temp, dim=-1)  # (B, M)
            align_loss = F.kl_div(
                torch.log(router_probs + 1e-8),
                sim_dist,
                reduction="batchmean",
            )
        elif self.similarity_align_mode == "top1_mse":
            best_sim_pct = sim_pct.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)
            max_prob = router_probs.max(dim=-1).values
            align_loss = F.cross_entropy(
                torch.log(router_probs + 1e-8),
                best_idx,
            ) + F.mse_loss(max_prob, best_sim_pct)
        else:
            align_loss = torch.zeros((), device=mode_preds.device)

        return align_loss, sim_pct.max(dim=-1).values.mean(), router_probs.max(dim=-1).values.mean()

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update target branch via EMA when `use_ema=True`, or direct sync (`m=0.0`) otherwise."""
        if momentum is not None:
            m = momentum
        else:
            m = self.ema_momentum if self.use_ema else 0.0

        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.backbone, self.target_backbone),
            (self.view_lifter, self.target_view_lifter),
            (self.embed_noise, self.target_embed_noise),
        ]
        if self.target_router_enabled:
            pairs.extend(
                [
                    (self.predictor_hw, self.target_predictor_hw),
                    (self.predictor_dh, self.target_predictor_dh),
                    (self.predictor_wd, self.target_predictor_wd),
                ]
            )

        for online_mod, target_mod in pairs:
            for online_p, target_p in zip(
                online_mod.parameters(),
                target_mod.parameters(),
                strict=True,
            ):
                target_p.data.mul_(m).add_(online_p.data, alpha=1.0 - m)

    def forward(
        self,
        multi_cam_images: torch.Tensor,
        fixed_split: tuple[torch.Tensor, torch.Tensor] | None = None,
        forced_dropped_planes: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Lift multi-camera views, compute per-plane SIGReg, and match via signed W."""
        b = multi_cam_images.shape[0]  # (B, N_cam, C, H_img, W_img)
        device = multi_cam_images.device

        # 1. Online branch encodes/lifts views, evaluates per-plane SIGReg, then drops 1..2 planes.
        online_cam_tokens = self._encode_cameras(self.backbone, multi_cam_images)  # (B, N_cam, N_img, D)
        online_planes = self.view_lifter(online_cam_tokens)  # dict of (B, N_p, D)

        if self.sigreg is not None:
            loss_sigreg = (
                self.sigreg(online_planes["hw"])
                + self.sigreg(online_planes["dh"])
                + self.sigreg(online_planes["wd"])
            )  # scalar () summed per plane
        else:
            loss_sigreg = torch.zeros((), device=device)  # scalar ()

        if self.sadl is not None:
            encoder_h = online_cam_tokens.mean(dim=1)  # (B, N_img, D)
            lifted_z = torch.cat(
                [online_planes["hw"], online_planes["dh"], online_planes["wd"]],
                dim=1,
            )  # (B, N_hw + N_dh + N_wd, D)
            sadl_out = self.sadl(
                encoder_h=encoder_h,
                projector_z=lifted_z,
                reg_loss=loss_sigreg if self.sigreg is not None else None,
            )
            loss_sadl = sadl_out["loss"]  # scalar ()
            sadl_demand_q = sadl_out["demand_q"]  # scalar ()
            sadl_supply_k = sadl_out["supply_k"]  # scalar ()
        else:
            loss_sadl = torch.zeros((), device=device)  # scalar ()
            sadl_demand_q = torch.zeros((), device=device)  # scalar ()
            sadl_supply_k = torch.zeros((), device=device)  # scalar ()

        noisy_planes: dict[str, torch.Tensor] = {}
        noise_stds: list[torch.Tensor] = []
        for name, feat in online_planes.items():
            noisy_feat, mean_std = self.embed_noise(feat)
            noisy_planes[name] = noisy_feat
            noise_stds.append(mean_std)

        dropped_planes_dict, dropped_names = self.plane_dropout(
            noisy_planes,
            forced_dropped=forced_dropped_planes,
        )
        surviving_planes = tuple(
            name for name in ("hw", "dh", "wd") if name not in dropped_names
        )

        # 2. Sample masked target indices per plane and assemble context from surviving 1..3 planes.
        context_indices: dict[str, torch.Tensor] = {}
        target_indices: dict[str, torch.Tensor] = {}
        for name in ("hw", "dh", "wd"):
            if fixed_split is not None:
                ctx_idx, tgt_idx = fixed_split[0].to(device), fixed_split[1].to(device)
            else:
                ctx_idx, tgt_idx = self._sample_plane_split(b, dropped_planes_dict[name].shape[1], device)
            context_indices[name] = ctx_idx
            target_indices[name] = tgt_idx

        cross_ctx, cross_plane_ids, cross_pos_ids = self._assemble_cross_plane_context(
            dropped_planes_dict,
            context_indices,
            device,
            active_planes=surviving_planes,
        )

        # 3. Target branch encodes un-dropped views and runs target RouterCrossPlanePredictors.
        outputs: dict[str, Any] = {
            "dropped_planes": dropped_names,
            "surviving_planes": surviving_planes,
            "embed_noise_std": sum(noise_stds) / 3.0,
            "loss_sigreg": loss_sigreg,
            "loss_sadl": loss_sadl,
            "sadl_demand_q": sadl_demand_q,
            "sadl_supply_k": sadl_supply_k,
            "lifted_planes": {name: feat.detach() for name, feat in online_planes.items()},
            "target_indices": target_indices,
        }
        tgt_latents_by_plane: dict[str, torch.Tensor] = {}
        tgt_probs_by_plane: dict[str, torch.Tensor] = {}
        tgt_raw_plane_by_plane: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            tgt_cam_tokens = self._encode_cameras(self.target_backbone, multi_cam_images)  # (B, N_cam, N_img, D)
            tgt_planes = self.target_view_lifter(tgt_cam_tokens)  # dict of (B, N_p, D)

            self.target_embed_noise.train(self.training)
            tgt_planes = {
                name: self.target_embed_noise(feat)[0]
                for name, feat in tgt_planes.items()
            }
            for name in ("hw", "dh", "wd"):
                gathered_tgt = self._gather_tokens(tgt_planes[name], target_indices[name])  # (B, N_tgt_p, D)
                tgt_raw_plane_by_plane[name] = F.layer_norm(gathered_tgt, (gathered_tgt.shape[-1],))

            if self.target_router_enabled:
                tgt_cross_ctx, tgt_plane_ids, tgt_pos_ids = self._assemble_cross_plane_context(
                    tgt_planes,
                    context_indices,
                    device,
                )
                for name in ("hw", "dh", "wd"):
                    tgt_pred = getattr(self, f"target_predictor_{name}")
                    if hasattr(tgt_pred, "router"):
                        tgt_pred.router.train(self.training)
                        tgt_out = tgt_pred(
                            context_tokens=tgt_cross_ctx,
                            context_plane_ids=tgt_plane_ids,
                            context_pos_ids=tgt_pos_ids,
                            target_plane_id=self.PLANE_IDS[name],
                            target_pos_ids=target_indices[name],
                            return_details=True,
                        )
                        raw_tgt = tgt_out["mode_preds"]  # (B, M, N_tgt_p, D)
                        tgt_probs_by_plane[name] = tgt_out["router_probs"]  # (B, M)
                        outputs[f"target_router_probs_{name}"] = tgt_out["router_probs"]
                    else:
                        raw_tgt = tgt_pred(
                            context_tokens=tgt_cross_ctx,
                            context_plane_ids=tgt_plane_ids,
                            context_pos_ids=tgt_pos_ids,
                            target_plane_id=self.PLANE_IDS[name],
                            target_pos_ids=target_indices[name],
                        )  # (B, N_tgt_p, D)
                    tgt_latents_by_plane[name] = F.layer_norm(raw_tgt, (raw_tgt.shape[-1],))
            else:
                for name in ("hw", "dh", "wd"):
                    gathered = self._gather_tokens(tgt_planes[name], target_indices[name])  # (B, N_tgt_p, D)
                    tgt_latents_by_plane[name] = F.layer_norm(gathered, (gathered.shape[-1],))

        # 4. Run the 3 online predictors and match candidate embeddings via signed W or pairwise L1.
        predictors = {
            "hw": self.predictor_hw,
            "dh": self.predictor_dh,
            "wd": self.predictor_wd,
        }
        total_loss = torch.zeros((), device=device)
        total_align = torch.zeros((), device=device)
        total_balance = torch.zeros((), device=device)
        total_mode_div = torch.zeros((), device=device)
        total_infomax = torch.zeros((), device=device)

        for name, predictor in predictors.items():
            tgt_latents = tgt_latents_by_plane[name]  # (B, M, N_tgt_p, D) or (B, N_tgt_p, D)
            if hasattr(predictor, "num_modes"):
                pred_out = predictor(
                    context_tokens=cross_ctx,
                    context_plane_ids=cross_plane_ids,
                    context_pos_ids=cross_pos_ids,
                    target_plane_id=self.PLANE_IDS[name],
                    target_pos_ids=target_indices[name],
                    return_details=True,
                )
                pred_modes = pred_out["mode_preds"]  # (B, M, N_tgt_p, D)
                pred_probs = pred_out["router_probs"]  # (B, M)
                align_probs = pred_out.get("token_probs", pred_probs)  # (B, N_tgt_p, M) or (B, M)

                if tgt_latents.ndim == 3:
                    tgt_modes = tgt_latents.unsqueeze(1)  # (B, 1, N_tgt_p, D)
                    tgt_probs = torch.ones((b, 1), device=device)  # (B, 1)
                else:
                    tgt_modes = tgt_latents  # (B, M, N_tgt_p, D)
                    tgt_probs = tgt_probs_by_plane[name]  # (B, M)

                if "pred_latents" in pred_out:
                    pred_latents = pred_out["pred_latents"]  # (B, N_tgt_p, D)
                    plane_loss = F.smooth_l1_loss(pred_latents, tgt_latents)  # scalar ()
                    align_tgt = tgt_raw_plane_by_plane[name].unsqueeze(1).expand_as(pred_modes)
                    align_loss, sim_max, prob_max = self._compute_router_alignment(
                        pred_modes,
                        align_probs,
                        align_tgt,
                    )
                    outputs[f"pred_{name}"] = pred_latents
                    outputs[f"target_{name}"] = tgt_latents
                elif self.matcher_mode == "signed":
                    matcher = getattr(self, f"matcher_{name}")
                    match_out = matcher(
                        e_pred=pred_modes,
                        p_pred=pred_probs,
                        e_targ=tgt_modes,
                        p_targ=tgt_probs,
                    )
                    plane_loss = match_out["loss"]  # scalar ()
                    outputs[f"signed_w_{name}"] = match_out["w"]  # (B, M, K)
                    outputs[f"loss_emb_{name}"] = match_out["loss_emb"]
                    outputs[f"loss_prob_{name}"] = match_out["loss_prob"]
                    # Align online router probs to how well each candidate predicts the true scene target.
                    align_tgt = tgt_raw_plane_by_plane[name].unsqueeze(1).expand_as(pred_modes)
                    align_loss, sim_max, prob_max = self._compute_router_alignment(
                        pred_modes,
                        align_probs,
                        align_tgt,
                    )
                elif self.matcher_mode == "wta":
                    wta_out = self.wta_loss(pred_modes, tgt_raw_plane_by_plane[name])
                    plane_loss = wta_out["loss"]  # scalar ()
                    outputs[f"wta_best_idx_{name}"] = wta_out["best_idx"]  # (B,)
                    align_tgt = tgt_raw_plane_by_plane[name].unsqueeze(1).expand_as(pred_modes)
                    align_loss, sim_max, prob_max = self._compute_router_alignment(
                        pred_modes,
                        align_probs,
                        align_tgt,
                    )
                else:
                    tgt_exp = tgt_modes.expand_as(pred_modes)
                    plane_loss = F.smooth_l1_loss(pred_modes, tgt_exp)
                    align_tgt = tgt_raw_plane_by_plane[name].unsqueeze(1).expand_as(pred_modes)
                    align_loss, sim_max, prob_max = self._compute_router_alignment(
                        pred_modes,
                        align_probs,
                        align_tgt,
                    )

                div_loss = (
                    self.mode_diversity(pred_modes)
                    if self.mode_diversity is not None
                    else torch.zeros((), device=device)
                )
                outputs[f"pred_{name}"] = outputs.get(f"pred_{name}", pred_modes)
                outputs[f"target_{name}"] = outputs.get(
                    f"target_{name}",
                    tgt_modes if tgt_modes.shape[1] == pred_modes.shape[1] else tgt_modes.expand_as(pred_modes),
                )
                outputs[f"router_probs_{name}"] = pred_probs
                if "token_probs" in pred_out:
                    outputs[f"token_probs_{name}"] = pred_out["token_probs"]
                outputs[f"sim_max_{name}"] = sim_max
                outputs[f"prob_max_{name}"] = prob_max
                outputs[f"entropy_{name}"] = pred_out["entropy"]
                outputs[f"active_modes_{name}"] = pred_out["active_modes"]
                outputs[f"loss_mode_div_{name}"] = div_loss
                outputs[f"loss_infomax_{name}"] = pred_out["infomax_loss"]
                total_align = total_align + align_loss
                total_balance = total_balance + pred_out["balance_loss"]
                total_mode_div = total_mode_div + div_loss
                total_infomax = total_infomax + pred_out["infomax_loss"]
            else:
                pred_latents = predictor(
                    context_tokens=cross_ctx,
                    context_plane_ids=cross_plane_ids,
                    context_pos_ids=cross_pos_ids,
                    target_plane_id=self.PLANE_IDS[name],
                    target_pos_ids=target_indices[name],
                )  # (B, N_tgt_p, D)
                plane_loss = F.smooth_l1_loss(pred_latents, tgt_latents)  # scalar ()
                outputs[f"pred_{name}"] = pred_latents
                outputs[f"target_{name}"] = tgt_latents

            outputs[f"loss_{name}"] = plane_loss
            total_loss = total_loss + plane_loss

        outputs["loss_align"] = total_align / 3.0  # scalar ()
        outputs["loss_balance"] = total_balance / 3.0  # scalar ()
        outputs["loss_mode_div"] = total_mode_div / 3.0  # scalar ()
        outputs["loss_infomax"] = total_infomax / 3.0  # scalar ()
        outputs["loss"] = (
            (total_loss / 3.0)
            + self.align_weight * outputs["loss_align"]
            + self.balance_loss_weight * outputs["loss_balance"]
            + self.sigreg_weight * outputs["loss_sigreg"]
            + self.sadl_weight * outputs["loss_sadl"]
            + self.mode_diversity_weight * outputs["loss_mode_div"]
            + self.infomax_loss_weight * outputs["loss_infomax"]
        )  # scalar ()
        return outputs
