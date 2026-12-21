"""Inter-mode cosine orthogonality regularizer preventing candidate mode collapse."""

import torch
import torch.nn.functional as F

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class ModeDiversityLoss(BaseLoss):
    """Penalizes pairwise cosine similarity across ``M`` candidate mode predictions."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, mode_preds: torch.Tensor) -> torch.Tensor:
        """Compute mean squared off-diagonal cosine similarity across candidate modes ``(B, M, ...)``."""
        if mode_preds.ndim < 3:
            raise ValueError(f"Expected mode_preds with ndim >= 3 (B, M, ...), got {tuple(mode_preds.shape)}.")
        b, m = mode_preds.shape[0], mode_preds.shape[1]
        if m < 2:
            raise ValueError(f"num_modes (dim=1) must be >= 2 to compute diversity, got {m}.")

        # 1. Per-sample cosine orthogonality across the M candidate predictions.
        flat_sample = mode_preds.flatten(2)  # (B, M, D_flat)
        unit_sample = F.normalize(flat_sample, dim=-1, eps=self.eps)  # (B, M, D_flat)
        gram_sample = torch.bmm(unit_sample, unit_sample.transpose(1, 2))  # (B, M, M)

        eye = torch.eye(m, device=mode_preds.device, dtype=mode_preds.dtype)  # (M, M)
        off_mask = 1.0 - eye  # (M, M)
        denom_pairs = float(m * (m - 1))
        sample_div = ((gram_sample * off_mask.unsqueeze(0)) ** 2).sum() / (float(b) * denom_pairs)  # scalar ()

        # 2. Batch-level cosine orthogonality so modes do not share directions across scenes.
        flat_batch = mode_preds.transpose(0, 1).flatten(1)  # (M, B * D_flat)
        unit_batch = F.normalize(flat_batch, dim=-1, eps=self.eps)  # (M, B * D_flat)
        gram_batch = torch.matmul(unit_batch, unit_batch.transpose(0, 1))  # (M, M)
        batch_div = ((gram_batch * off_mask) ** 2).sum() / denom_pairs  # scalar ()

        return 0.5 * (sample_div + batch_div)  # scalar ()
