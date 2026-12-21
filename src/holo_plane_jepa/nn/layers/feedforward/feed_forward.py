"""Transformer position-wise feed-forward network."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class FeedForward(nn.Module):
    """Two-layer GELU MLP applied independently to each token."""

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform (B, N, D) tokens through a wide GELU bottleneck."""
        x = self.fc1(x)  # (B, N, D_hidden)
        x = self.act(x)  # (B, N, D_hidden)
        x = self.drop1(x)  # (B, N, D_hidden)
        x = self.fc2(x)  # (B, N, D)
        x = self.drop2(x)  # (B, N, D)
        return x  # (B, N, D)
