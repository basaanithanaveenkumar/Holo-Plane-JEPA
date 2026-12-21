"""Learned input-dependent Gaussian noise perturbation layer for JEPA embeddings."""

import torch
import torch.nn.functional as F
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class LearnedGaussianNoise(nn.Module):
    """Adds learned per-channel Gaussian noise to online plane embeddings during training."""

    def __init__(
        self,
        embed_dim: int,
        enabled: bool = False,
        min_std: float = 0.0,
    ) -> None:
        super().__init__()
        if min_std < 0.0:
            raise ValueError(f"min_std must be non-negative, got {min_std}.")

        self.enabled = enabled
        self.min_std = min_std
        self.noise_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perturb ``(B, N_p, D)`` tokens when ``enabled=True`` and in training mode."""
        sigma = F.softplus(self.noise_proj(x)) + self.min_std  # (B, N_p, D)
        mean_std = sigma.mean()  # scalar ()
        if not self.enabled or not self.training:
            return x, mean_std  # (B, N_p, D), scalar ()

        eps = torch.randn_like(x)  # (B, N_p, D)
        noisy = x + eps * sigma  # (B, N_p, D)
        return noisy, mean_std  # (B, N_p, D), scalar ()
