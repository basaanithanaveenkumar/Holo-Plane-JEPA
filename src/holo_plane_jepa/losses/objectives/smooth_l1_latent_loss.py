"""Smooth L1 latent-space matching loss for JEPA predictors."""

import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class SmoothL1LatentLoss(BaseLoss):
    """Computes Smooth L1 (Huber) distance between predicted and target latents."""

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        if beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {beta}.")
        self.beta = beta

    def forward(self, pred_latents: Tensor, target_latents: Tensor) -> Tensor:
        """Return scalar Smooth L1 loss for matching tensor shapes."""
        # Step 1: validate matching tensor shapes.
        if pred_latents.shape != target_latents.shape:
            raise ValueError(
                f"Shape mismatch: pred {tuple(pred_latents.shape)} vs "
                f"target {tuple(target_latents.shape)}."
            )
        # Step 2: compute Smooth L1 loss over all elements.
        return F.smooth_l1_loss(pred_latents, target_latents, beta=self.beta)  # scalar ()
