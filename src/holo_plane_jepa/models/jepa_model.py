"""Minimal Joint-Embedding Predictive Architecture (JEPA) model assembly."""

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import BACKBONES, MODELS, PREDICTORS


@MODELS.register_module()
class JepaModel(nn.Module):
    """Trains a context encoder and predictor against an EMA target encoder."""

    def __init__(
        self,
        backbone: dict[str, Any],
        predictor: dict[str, Any],
        mask_ratio: float = 0.5,
        ema_momentum: float = 0.996,
    ) -> None:
        super().__init__()
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}.")
        if not 0.0 <= ema_momentum <= 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1], got {ema_momentum}.")

        self.mask_ratio = mask_ratio
        self.ema_momentum = ema_momentum

        self.context_encoder = build_from_cfg(backbone, BACKBONES)
        self.target_encoder = deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)
        self.target_encoder.eval()

        self.predictor = build_from_cfg(predictor, PREDICTORS)

    def _sample_mask_indices(
        self,
        batch_size: int,
        num_patches: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split patch indices into visible context and masked target subsets."""
        num_masked = max(1, min(num_patches - 1, int(round(num_patches * self.mask_ratio))))
        num_context = num_patches - num_masked

        noise = torch.rand(batch_size, num_patches, device=device)  # (B, N)
        perm = torch.argsort(noise, dim=1)  # (B, N)
        context_indices = perm[:, :num_context].sort(dim=1).values  # (B, N_ctx)
        target_indices = perm[:, num_context:].sort(dim=1).values  # (B, N_tgt)
        return context_indices, target_indices

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None) -> None:
        """Update target encoder weights using exponential moving average (EMA)."""
        m = self.ema_momentum if momentum is None else momentum
        for ctx_param, tgt_param in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
            strict=True,
        ):
            tgt_param.data.mul_(m).add_(ctx_param.data, alpha=1.0 - m)

    def forward(
        self,
        images: torch.Tensor,
        context_indices: torch.Tensor | None = None,
        target_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute masked latent prediction loss and return predicted/target latents."""
        b = images.shape[0]  # (B, C, H, W)
        num_patches = self.context_encoder.num_patches

        if context_indices is None or target_indices is None:
            context_indices, target_indices = self._sample_mask_indices(
                batch_size=b,
                num_patches=num_patches,
                device=images.device,
            )  # (B, N_ctx), (B, N_tgt)

        with torch.no_grad():
            full_target_latents = self.target_encoder(images)  # (B, N, D)
            full_target_latents = F.layer_norm(
                full_target_latents,
                (full_target_latents.shape[-1],),
            )  # (B, N, D)
            tgt_gather = target_indices.unsqueeze(-1).expand(
                -1, -1, full_target_latents.shape[-1]
            )  # (B, N_tgt, D)
            target_latents = torch.gather(full_target_latents, dim=1, index=tgt_gather)  # (B, N_tgt, D)

        context_latents = self.context_encoder(
            images,
            keep_indices=context_indices,
        )  # (B, N_ctx, D)
        pred_latents = self.predictor(
            context_latents,
            context_indices,
            target_indices,
        )  # (B, N_tgt, D)

        loss = F.smooth_l1_loss(pred_latents, target_latents)  # scalar ()
        return {
            "loss": loss,
            "pred_latents": pred_latents,
            "target_latents": target_latents,
            "context_indices": context_indices,
            "target_indices": target_indices,
        }
