"""Linear probe head for decoding geometric coordinates from a single TPV plane."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class PlaneProbe(nn.Module):
    """Maps flattened tokens from one tri-plane (HW, DH, or WD) to target coordinates."""

    def __init__(
        self,
        num_tokens: int,
        embed_dim: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.out_dim = out_dim

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(num_tokens * embed_dim, out_dim)

    def forward(self, plane_tokens: torch.Tensor) -> torch.Tensor:
        """Predict target coordinates ``(B, out_dim)`` from ``(B, N_p, D)`` tokens."""
        _b, n_p, d = plane_tokens.shape  # (B, N_p, D)
        if n_p != self.num_tokens or d != self.embed_dim:
            raise ValueError(
                f"Expected plane tokens of shape (*, {self.num_tokens}, {self.embed_dim}), "
                f"got (*, {n_p}, {d})."
            )
        x = self.norm(plane_tokens)  # (B, N_p, D)
        x = x.flatten(1, 2)  # (B, N_p * D)
        out = self.head(x)  # (B, out_dim)
        return out  # (B, out_dim)
