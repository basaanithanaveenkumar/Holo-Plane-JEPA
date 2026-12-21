"""From-scratch Multi-Head Self-Attention layer."""

import math

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class MultiHeadSelfAttention(nn.Module):
    """Computes scaled dot-product multi-head self-attention step by step."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Separate linear projections make Q, K, V roles explicit and readable.
        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.key_linear = nn.Linear(embed_dim, embed_dim)
        self.value_linear = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.out_linear = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)
        self.capture_attn: bool = False
        self.last_attn_weights: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Apply multi-head self-attention to a (B, N, D) token tensor."""
        # 1. Project inputs into queries, keys, and values, then split into heads.
        q = self.q_linear(x)  # (B, N, D)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N, H, d_h)
        q = q.transpose(1, 2)  # (B, H, N, d_h)

        key = self.key_linear(x)  # (B, N, D)
        key = key.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N, H, d_h)
        key = key.transpose(1, 2)  # (B, H, N, d_h)

        value = self.value_linear(x)  # (B, N, D)
        value = value.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N, H, d_h)
        value = value.transpose(1, 2)  # (B, H, N, d_h)

        # 2. Compute scaled dot-product attention weights across token pairs.
        weights = q @ key.transpose(-2, -1)  # (B, H, N, N)
        weights = weights * self.scale  # (B, H, N, N)
        weights = weights.softmax(dim=-1)  # (B, H, N, N)
        if self.capture_attn:
            self.last_attn_weights = weights.detach()
        weights = self.attn_drop(weights)  # (B, H, N, N)

        # 3. Mix values with attention weights and merge heads back to (B, N, D).
        out = weights @ value  # (B, H, N, d_h)
        out = out.transpose(1, 2)  # (B, N, H, d_h)
        out = out.flatten(2, 3)  # (B, N, D)
        out = self.out_linear(out)  # (B, N, D)
        out = self.proj_drop(out)  # (B, N, D)

        if return_details:
            return {"q": q, "key": key, "value": value, "weights": weights, "out": out}
        return out  # (B, N, D)
