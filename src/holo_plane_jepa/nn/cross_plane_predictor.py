"""Cross-plane Transformer predictor for reconstructing masked tri-plane latents."""

import torch
import torch.nn as nn

from holo_plane_jepa.nn.transformer_block import TransformerBlock
from holo_plane_jepa.registries.instances import PREDICTORS


@PREDICTORS.register_module()
class CrossPlanePredictor(nn.Module):
    """Predicts masked latents on one target plane using context from all three planes."""

    def __init__(
        self,
        max_tokens_per_plane: int = 64,
        context_dim: int = 96,
        predictor_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_tokens_per_plane = max_tokens_per_plane
        self.predictor_dim = predictor_dim

        self.input_proj = nn.Linear(context_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.plane_embed = nn.Embedding(3, predictor_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens_per_plane, predictor_dim))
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
        context_plane_ids: torch.Tensor,
        context_pos_ids: torch.Tensor,
        target_plane_id: int,
        target_pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target-plane latents from cross-plane visible context tokens."""
        b, n_ctx, _ = context_tokens.shape  # (B, N_ctx, D_ctx)
        n_tgt = target_pos_ids.shape[1]  # scalar N_tgt

        # 1. Project visible cross-plane tokens and tag each with its plane and spatial position.
        ctx = self.input_proj(context_tokens)  # (B, N_ctx, D_pred)
        ctx_plane = self.plane_embed(context_plane_ids)  # (B, N_ctx, D_pred)
        pos_batch = self.pos_embed.expand(b, -1, -1)  # (B, N_max, D_pred)
        ctx_pos_idx = context_pos_ids.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_ctx, D_pred)
        ctx_pos = torch.gather(pos_batch, dim=1, index=ctx_pos_idx)  # (B, N_ctx, D_pred)
        ctx = ctx + ctx_plane + ctx_pos  # (B, N_ctx, D_pred)

        # 2. Build mask queries tagged with the target plane ID and target spatial positions.
        tgt_plane_ids = torch.full((b, n_tgt), target_plane_id, dtype=torch.long, device=context_tokens.device)  # (B, N_tgt)
        tgt_plane = self.plane_embed(tgt_plane_ids)  # (B, N_tgt, D_pred)
        tgt_pos_idx = target_pos_ids.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_tgt, D_pred)
        tgt_pos = torch.gather(pos_batch, dim=1, index=tgt_pos_idx)  # (B, N_tgt, D_pred)
        tgt_queries = self.mask_token.expand(b, n_tgt, -1) + tgt_plane + tgt_pos  # (B, N_tgt, D_pred)

        # 3. Attend across all context planes and target queries, then project predicted latents.
        seq = torch.cat([ctx, tgt_queries], dim=1)  # (B, N_ctx + N_tgt, D_pred)
        for block in self.blocks:
            seq = block(seq)  # (B, N_ctx + N_tgt, D_pred)

        seq = self.norm(seq)  # (B, N_ctx + N_tgt, D_pred)
        pred_tgt = seq[:, n_ctx:, :]  # (B, N_tgt, D_pred)
        pred_latents = self.output_proj(pred_tgt)  # (B, N_tgt, D_ctx)
        return pred_latents  # (B, N_tgt, D_ctx)
