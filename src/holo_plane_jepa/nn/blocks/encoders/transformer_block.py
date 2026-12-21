"""Pre-Norm Transformer encoder block."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.layers.attention.multi_head_self_attention import (
    MultiHeadSelfAttention,
)
from holo_plane_jepa.nn.layers.feedforward.feed_forward import FeedForward


@BLOCKS.register()
class TransformerBlock(nn.Module):
    """Combines Pre-Norm multi-head self-attention and MLP with residual links."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = FeedForward(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and feed-forward residual sublayers to (B, N, D)."""
        normed1 = self.norm1(x)  # (B, N, D)
        attn_out = self.attn(normed1)  # (B, N, D)
        x = x + attn_out  # (B, N, D)

        normed2 = self.norm2(x)  # (B, N, D)
        mlp_out = self.mlp(normed2)  # (B, N, D)
        x = x + mlp_out  # (B, N, D)
        return x  # (B, N, D)
