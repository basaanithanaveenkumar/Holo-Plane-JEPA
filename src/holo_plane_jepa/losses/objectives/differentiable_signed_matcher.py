"""Differentiable ternary signed matcher for compositional candidate-mode alignment."""

import torch
import torch.nn.functional as F
from torch import nn

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class DifferentiableSignedMatcher(BaseLoss):
    """Learns a {-1, 0, +1} assignment matrix W via Gumbel-Softmax STE for add/sub/alone matching."""

    signs: torch.Tensor

    def __init__(
        self,
        emb_dim: int = 96,
        hidden_dim: int = 128,
        prob_weight: float = 1.0,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.prob_weight = prob_weight
        self.tau = tau
        self.scorer = nn.Sequential(
            nn.Linear(2 * emb_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),  # logits for [-1, 0, +1]
        )
        self.register_buffer("signs", torch.tensor([-1.0, 0.0, 1.0]))

    def forward(
        self,
        e_pred: torch.Tensor,
        p_pred: torch.Tensor,
        e_targ: torch.Tensor,
        p_targ: torch.Tensor,
        tau: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute signed combination matrix W in {-1, 0, +1} and L1 embedding + prob loss."""
        temperature = self.tau if tau is None else tau
        has_tokens = e_pred.ndim == 4  # (B, K, N_tgt, D) vs (B, K, D)

        # 1. Summarize target spatial tokens per candidate mode for pairwise scoring.
        if has_tokens:
            ep_summary = e_pred.mean(dim=2)  # (B, K, D)
            et_summary = e_targ.mean(dim=2)  # (B, M, D)
        else:
            ep_summary = e_pred  # (B, K, D)
            et_summary = e_targ  # (B, M, D)

        b, k, d = ep_summary.shape  # (B, K, D)
        m = et_summary.shape[1]  # scalar M

        # 2. Score every (target j, candidate i) pair across [-1, 0, +1] states.
        ep = ep_summary.unsqueeze(1).expand(b, m, k, d)  # (B, M, K, D)
        et = et_summary.unsqueeze(2).expand(b, m, k, d)  # (B, M, K, D)
        pp = p_pred.unsqueeze(1).unsqueeze(-1).expand(b, m, k, 1)  # (B, M, K, 1)
        pt = p_targ.unsqueeze(2).unsqueeze(-1).expand(b, m, k, 1)  # (B, M, K, 1)

        pair_feats = torch.cat([et, ep, pt, pp], dim=-1)  # (B, M, K, 2D + 2)
        logits = self.scorer(pair_feats)  # (B, M, K, 3)

        # 3. Straight-through Gumbel-Softmax: exact {-1, 0, +1} forward, smooth backward.
        probs = F.gumbel_softmax(logits, tau=temperature, hard=self.training, dim=-1)  # (B, M, K, 3)
        w = (probs * self.signs).sum(dim=-1)  # (B, M, K)

        # 4. Apply signed combination matrix W to embeddings and probabilities.
        if has_tokens:
            e_combined = torch.einsum("bmk,bknd->bmnd", w, e_pred)  # (B, M, N_tgt, D)
        else:
            e_combined = torch.bmm(w, e_pred)  # (B, M, D)
        p_combined = torch.bmm(w, p_pred.unsqueeze(-1)).squeeze(-1)  # (B, M)

        loss_emb = F.smooth_l1_loss(e_combined, e_targ.detach())  # scalar ()
        loss_prob = F.l1_loss(p_combined, p_targ.detach())  # scalar ()
        total_loss = loss_emb + self.prob_weight * loss_prob  # scalar ()
        return {
            "loss": total_loss,
            "loss_emb": loss_emb,
            "loss_prob": loss_prob,
            "w": w,
            "e_combined": e_combined,
            "p_combined": p_combined,
        }
