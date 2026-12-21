"""From-scratch Multi-Head Cross-Attention layer with optional spatial attention bias."""

import math

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class MultiHeadCrossAttention(nn.Module):
    """Attends target query tokens to an external memory sequence (e.g. camera features)."""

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
        queries: torch.Tensor,
        memory: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Attend ``queries`` (B, N_q, D) to ``memory`` (B, N_m, D) with optional ``attn_bias``."""
        # 1. Project queries from target grid and keys/values from camera memory.
        q = self.q_linear(queries)  # (B, N_q, D)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N_q, H, d_h)
        q = q.transpose(1, 2)  # (B, H, N_q, d_h)

        key = self.key_linear(memory)  # (B, N_m, D)
        key = key.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N_m, H, d_h)
        key = key.transpose(1, 2)  # (B, H, N_m, d_h)

        value = self.value_linear(memory)  # (B, N_m, D)
        value = value.unflatten(-1, (self.num_heads, self.head_dim))  # (B, N_m, H, d_h)
        value = value.transpose(1, 2)  # (B, H, N_m, d_h)

        # 2. Score query-to-memory alignment, add optional 3D->2D spatial bias, and softmax.
        weights = q @ key.transpose(-2, -1)  # (B, H, N_q, N_m)
        weights = weights * self.scale  # (B, H, N_q, N_m)
        if attn_bias is not None:
            weights = weights + attn_bias  # broadcast (1/B, 1/H, N_q, N_m)
        weights = weights.softmax(dim=-1)  # (B, H, N_q, N_m)
        if self.capture_attn:
            self.last_attn_weights = weights.detach()
        weights = self.attn_drop(weights)  # (B, H, N_q, N_m)

        # 3. Aggregate memory values into each query and merge attention heads.
        out = weights @ value  # (B, H, N_q, d_h)
        out = out.transpose(1, 2)  # (B, N_q, H, d_h)
        out = out.flatten(2, 3)  # (B, N_q, D)
        out = self.out_linear(out)  # (B, N_q, D)
        out = self.proj_drop(out)  # (B, N_q, D)

        if return_details:
            return {"q": q, "key": key, "value": value, "weights": weights, "out": out}
        return out  # (B, N_q, D)
