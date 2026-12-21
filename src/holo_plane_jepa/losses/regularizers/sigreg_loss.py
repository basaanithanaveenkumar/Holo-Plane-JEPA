"""Sketched Isotropic Gaussian Regularization (SIGReg) via 1D random projections."""

import torch
import torch.nn.functional as F

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class SigRegLoss(BaseLoss):
    """Enforces isotropic N(0, I) embeddings across the batch via Epps-Pulley 1D CF test."""

    knots: torch.Tensor
    target_cf: torch.Tensor

    def __init__(
        self,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        if num_slices <= 0 or num_knots <= 0 or t_max <= 0.0:
            raise ValueError("num_slices, num_knots, and t_max must be positive.")

        self.num_slices = num_slices
        knots = torch.linspace(0.1, t_max, num_knots)
        target_cf = torch.exp(-0.5 * knots.pow(2))
        self.register_buffer("knots", knots)
        self.register_buffer("target_cf", target_cf)

    def forward(self, plane_tokens: torch.Tensor) -> torch.Tensor:
        """Compute per-plane SIGReg loss along batch dimension B for ``(B, N_p, D)``."""
        b, _n_p, d = plane_tokens.shape  # (B, N_p, D)
        if b < 2:
            return torch.zeros((), device=plane_tokens.device, dtype=plane_tokens.dtype)

        # 1. Sample random unit directions in D and project plane tokens onto 1D slices.
        directions = torch.randn(d, self.num_slices, device=plane_tokens.device, dtype=plane_tokens.dtype)  # (D, S)
        directions = F.normalize(directions, dim=0)  # (D, S)
        proj = plane_tokens @ directions  # (B, N_p, S)

        # 2. Evaluate empirical characteristic function across batch dim=0 at quadrature knots.
        angles = proj.unsqueeze(-1) * self.knots  # (B, N_p, S, K)
        ecf_real = torch.cos(angles).mean(dim=0)  # (N_p, S, K)
        ecf_imag = torch.sin(angles).mean(dim=0)  # (N_p, S, K)

        # 3. Compare against N(0, 1) CF exp(-t^2 / 2) weighted by Gaussian window.
        diff_sq = (ecf_real - self.target_cf).pow(2) + ecf_imag.pow(2)  # (N_p, S, K)
        weighted = diff_sq * self.target_cf  # (N_p, S, K)
        return weighted.mean()  # scalar ()
