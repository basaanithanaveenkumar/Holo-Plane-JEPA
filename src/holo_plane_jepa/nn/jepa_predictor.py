"""Lightweight Transformer predictor for JEPA masked latent prediction."""

import torch
import torch.nn as nn

from holo_plane_jepa.nn.transformer_block import TransformerBlock
from holo_plane_jepa.registries.instances import PREDICTORS


@PREDICTORS.register_module()
class JepaPredictor(nn.Module):
    """Predicts masked target latents from visible context latents and positions."""

    def __init__(
        self,
        num_patches: int = 64,
        context_dim: int = 96,
        predictor_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.predictor_dim = predictor_dim

        self.input_proj = nn.Linear(context_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=predictor_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.output_proj = nn.Linear(predictor_dim, context_dim)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Predict latent embeddings for ``target_indices`` given context tokens."""
        b, n_ctx, _ = context_tokens.shape  # (B, N_ctx, D_ctx)
        n_tgt = target_indices.shape[1]  # scalar N_tgt

        ctx = self.input_proj(context_tokens)  # (B, N_ctx, D_pred)
        pos_batch = self.pos_embed.expand(b, -1, -1)  # (B, N_all, D_pred)

        ctx_idx = context_indices.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_ctx, D_pred)
        ctx_pos = torch.gather(pos_batch, dim=1, index=ctx_idx)  # (B, N_ctx, D_pred)
        ctx = ctx + ctx_pos  # (B, N_ctx, D_pred)

        tgt_idx = target_indices.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_tgt, D_pred)
        tgt_pos = torch.gather(pos_batch, dim=1, index=tgt_idx)  # (B, N_tgt, D_pred)
        tgt_queries = self.mask_token.expand(b, n_tgt, -1) + tgt_pos  # (B, N_tgt, D_pred)

        seq = torch.cat([ctx, tgt_queries], dim=1)  # (B, N_ctx + N_tgt, D_pred)
        for block in self.blocks:
            seq = block(seq)  # (B, N_ctx + N_tgt, D_pred)

        seq = self.norm(seq)  # (B, N_ctx + N_tgt, D_pred)
        pred_tgt = seq[:, n_ctx:, :]  # (B, N_tgt, D_pred)
        pred_latents = self.output_proj(pred_tgt)  # (B, N_tgt, D_ctx)
        return pred_latents  # (B, N_tgt, D_ctx)
