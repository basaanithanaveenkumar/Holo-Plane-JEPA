"""Doubly-stochastic Sinkhorn-Knopp per-token router for balanced multi-mode TPV prediction."""

import math

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class SinkhornTokenRouter(nn.Module):
    """Assigns per-embedding mode probabilities ``(B, N_tgt, M)`` with equal mode load."""

    def __init__(
        self,
        in_dim: int,
        num_modes: int = 4,
        temperature: float = 0.5,
        num_iters: int = 5,
    ) -> None:
        super().__init__()
        if num_modes <= 0:
            raise ValueError(f"num_modes must be positive, got {num_modes}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        if num_iters <= 0:
            raise ValueError(f"num_iters must be positive, got {num_iters}.")

        self.num_modes = num_modes
        self.temperature = temperature
        self.num_iters = num_iters
        self.gate_linear = nn.Linear(in_dim, num_modes)

    def forward(self, token_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute balanced per-token probabilities ``(B, N_tgt, M)`` via Sinkhorn-Knopp."""
        b, n_tgt, _ = token_feats.shape  # (B, N_tgt, D_pred)
        logits = self.gate_linear(token_feats) / self.temperature  # (B, N_tgt, M)
        n_total = b * n_tgt

        # Run log-space Sinkhorn-Knopp over (B*N_tgt, M) so every mode gets equal 1/M mass.
        log_p = logits.reshape(n_total, self.num_modes)  # (B * N_tgt, M)
        col_target = math.log(float(n_total) / float(self.num_modes))
        for _ in range(self.num_iters):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)  # (B * N_tgt, M)
            log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True) + col_target  # (B * N_tgt, M)

        probs_flat = torch.exp(log_p)  # (B * N_tgt, M)
        probs_flat = probs_flat / probs_flat.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (B * N_tgt, M)
        token_probs = probs_flat.reshape(b, n_tgt, self.num_modes)  # (B, N_tgt, M)
        scene_probs = token_probs.mean(dim=1)  # (B, M)

        mean_usage = probs_flat.mean(dim=0)  # (M,)
        uniform = torch.full_like(mean_usage, 1.0 / float(self.num_modes))  # (M,)
        balance_loss = (mean_usage - uniform).pow(2).sum() * float(self.num_modes)  # scalar ()

        token_entropy = -(token_probs * torch.log(token_probs.clamp(min=1e-8))).sum(dim=-1).mean()  # scalar ()
        marginal_entropy = -(mean_usage * torch.log(mean_usage.clamp(min=1e-8))).sum()  # scalar ()
        infomax_loss = token_entropy - marginal_entropy  # scalar ()
        active_modes = (mean_usage > (0.5 / float(self.num_modes))).sum().to(token_probs.dtype)  # scalar ()

        return {
            "token_probs": token_probs,
            "router_probs": scene_probs,
            "balance_loss": balance_loss,
            "infomax_loss": infomax_loss,
            "entropy": token_entropy,
            "active_modes": active_modes,
        }
