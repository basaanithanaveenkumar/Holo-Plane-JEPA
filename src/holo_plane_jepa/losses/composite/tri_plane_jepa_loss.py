"""Composite loss aggregator for multi-plane, multi-mode TriPlaneJepaModel."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES
from holo_plane_jepa.losses.objectives.router_alignment_loss import RouterAlignmentLoss


@LOSSES.register()
class TriPlaneJepaLoss(BaseLoss):
    """Combines per-plane latent matching, router alignment, balance, diversity, and SIGReg."""

    def __init__(
        self,
        matcher_mode: str = "signed",
        similarity_align_mode: str = "soft_kl",
        similarity_temp: float = 0.1,
        align_weight: float = 1.0,
        balance_loss_weight: float = 0.0,
        sigreg_weight: float = 0.0,
        mode_diversity_weight: float = 0.0,
        infomax_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.matcher_mode = matcher_mode
        self.align_weight = align_weight
        self.balance_loss_weight = balance_loss_weight
        self.sigreg_weight = sigreg_weight
        self.mode_diversity_weight = mode_diversity_weight
        self.infomax_loss_weight = infomax_loss_weight
        self.router_align = RouterAlignmentLoss(
            align_mode=similarity_align_mode,
            temperature=similarity_temp,
        )

    def _match_multimode_plane(
        self,
        name: str,
        pred_out: dict[str, Tensor],
        tgt_latents: Tensor,
        tgt_probs: Tensor | None,
        tgt_raw_plane: Tensor,
        matcher: nn.Module | None,
        wta_loss: nn.Module | None,
        outputs: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pred_modes = pred_out["mode_preds"]  # (B, M, N_tgt, D)
        pred_probs = pred_out["router_probs"]  # (B, M)
        align_probs = pred_out.get("token_probs", pred_probs)  # (B, N_tgt, M) or (B, M)
        b = pred_modes.shape[0]
        device = pred_modes.device

        if tgt_latents.ndim == 3:
            tgt_modes = tgt_latents.unsqueeze(1)  # (B, 1, N_tgt, D)
            eff_tgt_probs = torch.ones((b, 1), device=device)  # (B, 1)
        else:
            tgt_modes = tgt_latents  # (B, M, N_tgt, D)
            eff_tgt_probs = tgt_probs if tgt_probs is not None else torch.ones((b, 1), device=device)

        if "pred_latents" in pred_out:
            pred_latents = pred_out["pred_latents"]  # (B, N_tgt, D)
            plane_loss = F.smooth_l1_loss(pred_latents, tgt_latents)  # scalar ()
            outputs[f"pred_{name}"] = pred_latents
            outputs[f"target_{name}"] = tgt_latents
        elif self.matcher_mode == "signed" and matcher is not None:
            match_out = matcher(
                e_pred=pred_modes,
                p_pred=pred_probs,
                e_targ=tgt_modes,
                p_targ=eff_tgt_probs,
            )
            plane_loss = match_out["loss"]  # scalar ()
            outputs[f"signed_w_{name}"] = match_out["w"]  # (B, M, K)
            outputs[f"loss_emb_{name}"] = match_out["loss_emb"]
            outputs[f"loss_prob_{name}"] = match_out["loss_prob"]
        elif self.matcher_mode == "wta" and wta_loss is not None:
            wta_out = wta_loss(pred_modes, tgt_raw_plane)
            plane_loss = wta_out["loss"]  # scalar ()
            outputs[f"wta_best_idx_{name}"] = wta_out["best_idx"]  # (B,)
        else:
            plane_loss = F.smooth_l1_loss(pred_modes, tgt_modes.expand_as(pred_modes))

        align_tgt = tgt_raw_plane.unsqueeze(1).expand_as(pred_modes)  # (B, M, N_tgt, D)
        align_out = self.router_align(pred_modes, align_probs, align_tgt)
        outputs[f"pred_{name}"] = outputs.get(f"pred_{name}", pred_modes)
        outputs[f"target_{name}"] = outputs.get(
            f"target_{name}",
            tgt_modes if tgt_modes.shape[1] == pred_modes.shape[1] else tgt_modes.expand_as(pred_modes),
        )
        return plane_loss, align_out["loss"], align_out["sim_max"], align_out["prob_max"]

    def forward(
        self,
        plane_preds: dict[str, Any],
        tgt_latents_by_plane: dict[str, Tensor],
        tgt_probs_by_plane: dict[str, Tensor],
        tgt_raw_plane_by_plane: dict[str, Tensor],
        loss_sigreg: Tensor,
        outputs: dict[str, Any],
        matchers: dict[str, nn.Module] | None = None,
        wta_loss: nn.Module | None = None,
        mode_diversity: nn.Module | None = None,
    ) -> dict[str, Any]:
        """Compute per-plane objectives and populate ``outputs`` with loss breakdown."""
        device = loss_sigreg.device
        total_loss = torch.zeros((), device=device)
        total_align = torch.zeros((), device=device)
        total_balance = torch.zeros((), device=device)
        total_mode_div = torch.zeros((), device=device)
        total_infomax = torch.zeros((), device=device)

        # Step 1: evaluate matching, alignment, and auxiliary losses per plane.
        for name in ("hw", "dh", "wd"):
            pred_val = plane_preds[name]
            tgt_latents = tgt_latents_by_plane[name]
            if isinstance(pred_val, dict):
                matcher = matchers.get(name) if matchers is not None else None
                plane_loss, align_loss, sim_max, prob_max = self._match_multimode_plane(
                    name=name,
                    pred_out=pred_val,
                    tgt_latents=tgt_latents,
                    tgt_probs=tgt_probs_by_plane.get(name),
                    tgt_raw_plane=tgt_raw_plane_by_plane[name],
                    matcher=matcher,
                    wta_loss=wta_loss,
                    outputs=outputs,
                )
                div_loss = (
                    mode_diversity(pred_val["mode_preds"])
                    if mode_diversity is not None
                    else torch.zeros((), device=device)
                )
                outputs[f"router_probs_{name}"] = pred_val["router_probs"]
                if "token_probs" in pred_val:
                    outputs[f"token_probs_{name}"] = pred_val["token_probs"]
                outputs[f"sim_max_{name}"] = sim_max
                outputs[f"prob_max_{name}"] = prob_max
                outputs[f"entropy_{name}"] = pred_val["entropy"]
                outputs[f"active_modes_{name}"] = pred_val["active_modes"]
                outputs[f"loss_mode_div_{name}"] = div_loss
                outputs[f"loss_infomax_{name}"] = pred_val["infomax_loss"]
                total_align = total_align + align_loss
                total_balance = total_balance + pred_val["balance_loss"]
                total_mode_div = total_mode_div + div_loss
                total_infomax = total_infomax + pred_val["infomax_loss"]
            else:
                plane_loss = F.smooth_l1_loss(pred_val, tgt_latents)  # scalar ()
                outputs[f"pred_{name}"] = pred_val
                outputs[f"target_{name}"] = tgt_latents

            outputs[f"loss_{name}"] = plane_loss
            total_loss = total_loss + plane_loss

        # Step 2: combine averaged plane objectives with weighted auxiliary regularizers.
        outputs["loss_align"] = total_align / 3.0  # scalar ()
        outputs["loss_balance"] = total_balance / 3.0  # scalar ()
        outputs["loss_mode_div"] = total_mode_div / 3.0  # scalar ()
        outputs["loss_infomax"] = total_infomax / 3.0  # scalar ()
        outputs["loss"] = (
            (total_loss / 3.0)
            + self.align_weight * outputs["loss_align"]
            + self.balance_loss_weight * outputs["loss_balance"]
            + self.sigreg_weight * loss_sigreg
            + self.mode_diversity_weight * outputs["loss_mode_div"]
            + self.infomax_loss_weight * outputs["loss_infomax"]
        )  # scalar ()
        return outputs
