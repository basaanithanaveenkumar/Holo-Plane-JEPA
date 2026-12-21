"""Router-based multi-mode cross-plane predictor outputting candidate embeddings without weighted sum."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.blocks.predictors.cross_plane_predictor import (
    CrossPlanePredictor,
)
from holo_plane_jepa.nn.layers.routing.noise_best_k_router import NoiseBestKRouter


@BLOCKS.register()
class RouterCrossPlanePredictor(nn.Module):
    """Predicts N candidate latent modes for one plane alongside NoiseBestKRouter scores."""

    def __init__(
        self,
        num_modes: int = 4,
        top_k: int = 4,
        max_tokens_per_plane: int = 64,
        context_dim: int = 96,
        predictor_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        balance_bias_strength: float = 0.0,
        exploration_noise_scale: float = 0.0,
        exploration_steps: int = 0,
        blend_modes: bool = False,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.blend_modes = blend_modes
        self.router = NoiseBestKRouter(
            in_dim=context_dim,
            num_modes=num_modes,
            top_k=top_k,
            balance_bias_strength=balance_bias_strength,
            exploration_noise_scale=exploration_noise_scale,
            exploration_steps=exploration_steps,
        )
        self.mode_predictors = nn.ModuleList(
            [
                CrossPlanePredictor(
                    max_tokens_per_plane=max_tokens_per_plane,
                    context_dim=context_dim,
                    predictor_dim=predictor_dim,
                    depth=depth,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_modes)
            ]
        )

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_plane_ids: torch.Tensor,
        context_pos_ids: torch.Tensor,
        target_plane_id: int,
        target_pos_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Predict N raw candidate mode latents ``(B, M, N_tgt, D_ctx)`` without weighted sum."""
        # 1. Route cross-plane context into per-mode probabilities (B, M).
        route_out = self.router(context_tokens)
        probs = route_out["probs"]  # (B, M)

        # 2. Evaluate each of the M mode predictors independently and keep candidates unblended.
        mode_outputs = [
            predictor(
                context_tokens=context_tokens,
                context_plane_ids=context_plane_ids,
                context_pos_ids=context_pos_ids,
                target_plane_id=target_plane_id,
                target_pos_ids=target_pos_ids,
            )
            for predictor in self.mode_predictors
        ]
        mode_preds = torch.stack(mode_outputs, dim=1)  # (B, M, N_tgt, D_ctx)

        if self.blend_modes:
            pred_latents = (probs.unsqueeze(-1).unsqueeze(-1) * mode_preds).sum(dim=1)  # (B, N_tgt, D_ctx)
        else:
            pred_latents = None

        if return_details:
            out = {
                "mode_preds": mode_preds,
                "router_probs": probs,
                "noise_std": route_out["noise_std"],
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
