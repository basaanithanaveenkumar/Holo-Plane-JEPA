"""Relaxed Winner-Take-All (Multiple Choice Learning) loss preventing mode cloning."""

import torch
import torch.nn.functional as F

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class RelaxedWtaLoss(BaseLoss):
    """Routes `(1 - epsilon)` gradient to the closest mode and `epsilon / M` to all modes."""

    def __init__(self, epsilon: float = 0.05, beta: float = 1.0) -> None:
        super().__init__()
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")
        if beta <= 0.0:
            raise ValueError(f"beta must be positive, got {beta}.")
        self.epsilon = epsilon
        self.beta = beta

    def forward(self, mode_preds: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute Relaxed-WTA loss across candidate predictions `(B, M, N_tgt, D)`."""
        if mode_preds.ndim != 4:
            raise ValueError(
                f"Expected 4D mode_preds tensor (B, M, N_tgt, D), got {tuple(mode_preds.shape)}."
            )
        if target.ndim == 3:
            target_exp = target.unsqueeze(1).expand_as(mode_preds)  # (B, M, N_tgt, D)
        elif target.ndim == 4 and target.shape[1] == 1:
            target_exp = target.expand_as(mode_preds)  # (B, M, N_tgt, D)
        elif target.ndim == 4 and target.shape == mode_preds.shape:
            target_exp = target  # (B, M, N_tgt, D)
        else:
            raise ValueError(
                f"Incompatible target shape {tuple(target.shape)} for mode_preds {tuple(mode_preds.shape)}."
            )

        # 1. Compute per-sample, per-mode Smooth L1 error across target tokens and channels.
        elem_loss = F.smooth_l1_loss(
            mode_preds,
            target_exp,
            reduction="none",
            beta=self.beta,
        )  # (B, M, N_tgt, D)
        per_mode_err = elem_loss.mean(dim=(2, 3))  # (B, M)

        # 2. Select each scene's winning candidate mode and compute Relaxed-WTA objective.
        best_err, best_idx = per_mode_err.min(dim=-1)  # (B,), (B,)
        mean_err = per_mode_err.mean(dim=-1)  # (B,)
        loss = ((1.0 - self.epsilon) * best_err + self.epsilon * mean_err).mean()  # scalar ()

        return {
            "loss": loss,
            "best_idx": best_idx,
            "per_mode_err": per_mode_err,
        }
