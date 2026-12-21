"""From-scratch Vision Transformer (ViT) image backbone."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.blocks.encoders.transformer_block import TransformerBlock
from holo_plane_jepa.nn.layers.embeddings.patch_embed import PatchEmbed


@BLOCKS.register()
class VisionTransformer(nn.Module):
    """Vision Transformer supporting full-image and masked-context encoding."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 96,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        keep_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode BCHW images into (B, N_out, D) patch representations.

        When ``keep_indices`` of shape ``(B, N_keep)`` is provided, only the
        selected visible patches are passed through the Transformer blocks.
        """
        tokens = self.patch_embed(x)  # (B, N, D)
        tokens = tokens + self.pos_embed  # (B, N, D)
        tokens = self.pos_drop(tokens)  # (B, N, D)

        if keep_indices is not None:
            gather_idx = keep_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)  # (B, N_keep, D)
            tokens = torch.gather(tokens, dim=1, index=gather_idx)  # (B, N_keep, D)

        for block in self.blocks:
            tokens = block(tokens)  # (B, N_out, D)

        tokens = self.norm(tokens)  # (B, N_out, D)
        return tokens  # (B, N_out, D)
