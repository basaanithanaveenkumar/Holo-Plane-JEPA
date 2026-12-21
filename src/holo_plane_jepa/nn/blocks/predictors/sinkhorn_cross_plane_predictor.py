"""Shared-trunk cross-plane predictor with Sinkhorn-balanced per-embedding routing."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.blocks.encoders.transformer_block import TransformerBlock
from holo_plane_jepa.nn.layers.routing.sinkhorn_token_router import SinkhornTokenRouter


@BLOCKS.register()
class SinkhornCrossPlanePredictor(nn.Module):
    """Shared cross-plane Transformer trunk with M mode heads and Sinkhorn per-token probs."""

    def __init__(
        self,
        num_modes: int = 4,
        max_tokens_per_plane: int = 144,
        context_dim: int = 256,
        predictor_dim: int = 128,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        temperature: float = 0.5,
        sinkhorn_iters: int = 5,
        blend_modes: bool = False,
        max_frames: int = 16,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.max_tokens_per_plane = max_tokens_per_plane
        self.predictor_dim = predictor_dim
        self.blend_modes = blend_modes

        self.input_proj = nn.Linear(context_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.plane_embed = nn.Embedding(3, predictor_dim)
        self.temporal_embed = nn.Embedding(max_frames, predictor_dim)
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

        self.router = SinkhornTokenRouter(
            in_dim=predictor_dim,
            num_modes=num_modes,
            temperature=temperature,
            num_iters=sinkhorn_iters,
        )
        self.mode_heads = nn.ModuleList(
            [nn.Linear(predictor_dim, context_dim) for _ in range(num_modes)]
        )

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_plane_ids: torch.Tensor,
        context_pos_ids: torch.Tensor,
        target_plane_id: int,
        target_pos_ids: torch.Tensor,
        return_details: bool = False,
        context_time_ids: torch.Tensor | None = None,
        target_time_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Predict M candidate TPV embeddings ``(B, M, N_tgt, D)`` and per-token probs ``(B, N_tgt, M)``."""
        b, n_ctx, _ = context_tokens.shape  # (B, N_ctx, D_ctx)
        n_tgt = target_pos_ids.shape[1]  # scalar N_tgt

        # 1. Project visible cross-plane tokens and tag with plane ID + spatial position (+ optional time).
        ctx = self.input_proj(context_tokens)  # (B, N_ctx, D_pred)
        ctx_plane = self.plane_embed(context_plane_ids)  # (B, N_ctx, D_pred)
        pos_batch = self.pos_embed.expand(b, -1, -1)  # (B, N_max, D_pred)
        ctx_pos_idx = context_pos_ids.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_ctx, D_pred)
        ctx_pos = torch.gather(pos_batch, dim=1, index=ctx_pos_idx)  # (B, N_ctx, D_pred)
        ctx = ctx + ctx_plane + ctx_pos  # (B, N_ctx, D_pred)
        if context_time_ids is not None:
            ctx = ctx + self.temporal_embed(context_time_ids)  # (B, N_ctx, D_pred)

        # 2. Build masked target queries tagged with target plane ID + spatial position (+ optional time).
        tgt_plane_ids = torch.full((b, n_tgt), target_plane_id, dtype=torch.long, device=context_tokens.device)  # (B, N_tgt)
        tgt_plane = self.plane_embed(tgt_plane_ids)  # (B, N_tgt, D_pred)
        tgt_pos_idx = target_pos_ids.unsqueeze(-1).expand(-1, -1, self.predictor_dim)  # (B, N_tgt, D_pred)
        tgt_pos = torch.gather(pos_batch, dim=1, index=tgt_pos_idx)  # (B, N_tgt, D_pred)
        tgt_queries = self.mask_token.expand(b, n_tgt, -1) + tgt_plane + tgt_pos  # (B, N_tgt, D_pred)
        if target_time_ids is not None:
            tgt_queries = tgt_queries + self.temporal_embed(target_time_ids)  # (B, N_tgt, D_pred)

        # 3. Run shared cross-plane Transformer trunk over [ctx, tgt_queries].
        seq = torch.cat([ctx, tgt_queries], dim=1)  # (B, N_ctx + N_tgt, D_pred)
        for block in self.blocks:
            seq = block(seq)  # (B, N_ctx + N_tgt, D_pred)
        seq = self.norm(seq)  # (B, N_ctx + N_tgt, D_pred)
        hidden_tgt = seq[:, n_ctx:, :]  # (B, N_tgt, D_pred)

        # 4. Compute Sinkhorn-balanced per-token probabilities and M candidate TPV embeddings.
        route_out = self.router(hidden_tgt)
        token_probs = route_out["token_probs"]  # (B, N_tgt, M)
        mode_preds = torch.stack([head(hidden_tgt) for head in self.mode_heads], dim=1)  # (B, M, N_tgt, D_ctx)

        if self.blend_modes:
            weights = token_probs.permute(0, 2, 1).unsqueeze(-1)  # (B, M, N_tgt, 1)
            pred_latents = (weights * mode_preds).sum(dim=1)  # (B, N_tgt, D_ctx)
        else:
            pred_latents = None

        if return_details:
            out: dict[str, torch.Tensor] = {
                "mode_preds": mode_preds,
                "token_probs": token_probs,
                "router_probs": route_out["router_probs"],
                "balance_loss": route_out["balance_loss"],
                "infomax_loss": route_out["infomax_loss"],
                "entropy": route_out["entropy"],
                "active_modes": route_out["active_modes"],
            }
            if pred_latents is not None:
                out["pred_latents"] = pred_latents
            return out
        if pred_latents is not None:
            return pred_latents  # (B, N_tgt, D_ctx)
        return mode_preds  # (B, M, N_tgt, D_ctx)
