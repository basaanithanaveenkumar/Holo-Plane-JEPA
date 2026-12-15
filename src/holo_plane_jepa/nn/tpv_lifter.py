"""TPVFormer-style multi-camera view lifter (blind cross-attention baseline with LayerNorm)."""

import torch
import torch.nn as nn

from holo_plane_jepa.nn.attention import MultiHeadSelfAttention
from holo_plane_jepa.nn.cross_attention import MultiHeadCrossAttention
from holo_plane_jepa.nn.mlp import FeedForward
from holo_plane_jepa.registries.instances import VIEW_LIFTERS


@VIEW_LIFTERS.register_module()
class TpvViewLifter(nn.Module):
    """Lifts multi-camera tokens onto orthogonal HW, DH, and WD tri-planes via blind cross-attention."""

    def __init__(
        self,
        num_cams: int = 3,
        tpv_h: int = 8,
        tpv_w: int = 8,
        tpv_z: int = 4,
        embed_dim: int = 96,
        num_heads: int = 4,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_cams <= 0 or tpv_h <= 0 or tpv_w <= 0 or tpv_z <= 0:
            raise ValueError("num_cams and TPV grid sizes must be positive integers.")

        self.num_cams = num_cams
        self.tpv_h = tpv_h
        self.tpv_w = tpv_w
        self.tpv_z = tpv_z
        self.embed_dim = embed_dim

        self.hw_tokens = tpv_h * tpv_w
        self.dh_tokens = tpv_z * tpv_h
        self.wd_tokens = tpv_w * tpv_z

        self.hw_queries = nn.Parameter(torch.zeros(1, self.hw_tokens, embed_dim))
        self.dh_queries = nn.Parameter(torch.zeros(1, self.dh_tokens, embed_dim))
        self.wd_queries = nn.Parameter(torch.zeros(1, self.wd_tokens, embed_dim))
        self.cam_embed = nn.Parameter(torch.zeros(1, num_cams, 1, embed_dim))
        nn.init.trunc_normal_(self.hw_queries, std=0.02)
        nn.init.trunc_normal_(self.dh_queries, std=0.02)
        nn.init.trunc_normal_(self.wd_queries, std=0.02)
        nn.init.trunc_normal_(self.cam_embed, std=0.02)

        self.cross_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.cross_attns = nn.ModuleList(
            [
                MultiHeadCrossAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.self_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.self_attns = nn.ModuleList(
            [
                MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.ffns = nn.ModuleList(
            [
                FeedForward(embed_dim=embed_dim, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, cam_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Lift ``(B, N_cam, N_img, D)`` camera tokens onto ``hw``, ``dh``, ``wd`` planes."""
        b, n_cam, _, d = cam_tokens.shape  # (B, N_cam, N_img, D)
        if n_cam != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} cameras, got {n_cam}.")
        if d != self.embed_dim:
            raise ValueError(f"Expected embed_dim {self.embed_dim}, got {d}.")

        # 1. Tag camera tokens with camera ID embeddings and flatten into memory.
        tagged_cams = cam_tokens + self.cam_embed  # (B, N_cam, N_img, D)
        memory = tagged_cams.flatten(1, 2)  # (B, N_cam * N_img, D)

        # 2. Concatenate learnable orthogonal plane queries.
        q_hw = self.hw_queries.expand(b, -1, -1)  # (B, H*W, D)
        q_dh = self.dh_queries.expand(b, -1, -1)  # (B, Z*H, D)
        q_wd = self.wd_queries.expand(b, -1, -1)  # (B, W*Z, D)
        tpv = torch.cat([q_hw, q_dh, q_wd], dim=1)  # (B, N_tpv, D)

        # 3. Run blind global cross-view attention, cross-plane self-attention, and FFN.
        for cross_norm, cross_attn, self_norm, self_attn, ffn_norm, ffn in zip(
            self.cross_norms,
            self.cross_attns,
            self.self_norms,
            self.self_attns,
            self.ffn_norms,
            self.ffns,
            strict=True,
        ):
            tpv = tpv + cross_attn(cross_norm(tpv), memory)  # (B, N_tpv, D)
            tpv = tpv + self_attn(self_norm(tpv))  # (B, N_tpv, D)
            tpv = tpv + ffn(ffn_norm(tpv))  # (B, N_tpv, D)

        tpv = self.out_norm(tpv)  # (B, N_tpv, D)
        hw, dh, wd = torch.split(
            tpv,
            [self.hw_tokens, self.dh_tokens, self.wd_tokens],
            dim=1,
        )  # (B, N_hw, D), (B, N_dh, D), (B, N_wd, D)
        return {"hw": hw, "dh": dh, "wd": wd}
