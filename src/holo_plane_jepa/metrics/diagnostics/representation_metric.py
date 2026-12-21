"""Tri-plane representation health diagnostics (norm share, D-axis ratio, RankMe, static prior)."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_metric import BaseMetric
from holo_plane_jepa.core.registries import METRICS


@METRICS.register()
class RepresentationMetric(BaseMetric):
    """Computes TPV collapse diagnostics across HW, DH, WD lifted and predicted planes."""

    @staticmethod
    def select_best_mode(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """Select the closest candidate mode ``(B, N, D)`` when ``pred`` is 4D ``(B, M, N, D)``."""
        tgt = target[:, 0] if target.ndim == 4 else target  # (B, N, D)
        if pred.ndim != 4:
            return pred, tgt
        sim = F.cosine_similarity(pred, tgt.unsqueeze(1).expand_as(pred), dim=-1).mean(dim=-1)
        best = sim.argmax(dim=1)  # (B,)
        b_idx = torch.arange(pred.shape[0], device=pred.device)
        return pred[b_idx, best], tgt  # (B, N, D), (B, N, D)

    @staticmethod
    def effective_rank(tokens: Tensor) -> float:
        """Compute RankMe effective rank ``exp(H(sigma))`` of ``(N, C)`` token matrix."""
        mat = tokens.detach().float().cpu()
        mat = mat - mat.mean(dim=0, keepdim=True)
        singular = torch.linalg.svdvals(mat)
        probs = singular / (singular.sum() + 1e-8)
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()
        return float(math.exp(entropy))

    def compute(
        self,
        lifted_planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        pred_map: dict[str, Tensor] | None = None,
        target_map: dict[str, Tensor] | None = None,
    ) -> dict[str, float]:
        """Compute plane norm share, D-axis variance ratios, effective rank, and cosine metrics."""
        metrics: dict[str, float] = {}
        norms: dict[str, float] = {}
        for plane in ("hw", "dh", "wd"):
            feat = lifted_planes[plane].detach().float().cpu()  # (B, N_p, D)
            norms[plane] = float(feat.norm(dim=-1).mean().item())
            metrics[f"repr/lifted_norm_{plane}"] = norms[plane]
            metrics[f"repr/lifted_std_{plane}"] = float(feat.std(unbiased=False).item())
            metrics[f"diag/effective_rank_{plane}"] = self.effective_rank(feat.reshape(-1, feat.shape[-1]))
            spatial_std = float(feat.std(dim=1, unbiased=False).mean().item())
            batch_std = float(feat.std(dim=0, unbiased=False).mean().item()) if feat.shape[0] > 1 else 0.0
            metrics[f"diag/spatial_std_{plane}"] = spatial_std
            metrics[f"diag/batch_std_{plane}"] = batch_std
            metrics[f"diag/static_prior_ratio_{plane}"] = spatial_std / (batch_std + 1e-6)

        norm_sum = sum(norms.values()) + 1e-8
        for plane in ("hw", "dh", "wd"):
            metrics[f"diag/norm_share_{plane}"] = norms[plane] / norm_sum

        d_dh, h_dh = plane_shapes["dh"]
        dh_grid = lifted_planes["dh"].detach().float().cpu().reshape(-1, d_dh, h_dh, lifted_planes["dh"].shape[-1])
        metrics["diag/height_var_ratio_dh"] = float(
            dh_grid.std(dim=1, unbiased=False).mean().item()
            / (dh_grid.std(dim=2, unbiased=False).mean().item() + 1e-6)
        )

        w_wd, d_wd = plane_shapes["wd"]
        wd_grid = lifted_planes["wd"].detach().float().cpu().reshape(-1, w_wd, d_wd, lifted_planes["wd"].shape[-1])
        metrics["diag/height_var_ratio_wd"] = float(
            wd_grid.std(dim=2, unbiased=False).mean().item()
            / (wd_grid.std(dim=1, unbiased=False).mean().item() + 1e-6)
        )

        if pred_map is not None and target_map is not None:
            for plane in ("hw", "dh", "wd"):
                pred_p, tgt_p = self.select_best_mode(
                    pred_map[plane].detach().float().cpu(),
                    target_map[plane].detach().float().cpu(),
                )
                cos = F.cosine_similarity(pred_p, tgt_p, dim=-1).mean().item()
                mse = F.mse_loss(pred_p, tgt_p).item()
                metrics[f"repr/pred_target_cos_{plane}"] = float(cos)
                metrics[f"repr/pred_target_mse_{plane}"] = float(mse)
        return metrics
