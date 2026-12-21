"""BEVFormer-style Temporal Self-Attention generalized to Tri-Perspective View planes."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.layers.attention.multi_head_cross_attention import (
    MultiHeadCrossAttention,
)
from holo_plane_jepa.nn.layers.feedforward.feed_forward import FeedForward


@BLOCKS.register()
class TpvTemporalSelfAttention(nn.Module):
    """Attends current TPV plane queries Q_t to concatenated history [H_{t-1}; Q_t]."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.temporal_attn = MultiHeadCrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

    def forward(
        self,
        curr_plane: torch.Tensor,
        prev_plane: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse current plane ``(B, N_p, D)`` with previous frame ``(B, N_p, D)``."""
        history = curr_plane if prev_plane is None else prev_plane  # (B, N_p, D)
        memory = torch.cat([history, curr_plane], dim=1)  # (B, 2 * N_p, D)
        q = self.norm1(curr_plane)  # (B, N_p, D)
        out = curr_plane + self.temporal_attn(q, memory)  # (B, N_p, D)
        out = out + self.ffn(self.norm2(out))  # (B, N_p, D)
        return out  # (B, N_p, D)

    def forward_sequence(self, plane_seq: torch.Tensor) -> torch.Tensor:
        """Recurrently fuse a ``(B, T, N_p, D)`` sequence over timesteps ``t = 0..T-1``."""
        t_steps = plane_seq.shape[1]  # scalar T
        outputs: list[torch.Tensor] = []
        prev: torch.Tensor | None = None
        for t in range(t_steps):
            curr = plane_seq[:, t]  # (B, N_p, D)
            updated = self.forward(curr, prev)  # (B, N_p, D)
            outputs.append(updated)
            prev = updated
        return torch.stack(outputs, dim=1)  # (B, T, N_p, D)
