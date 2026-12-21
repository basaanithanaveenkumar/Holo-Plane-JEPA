"""Supply And Demand Loss (SADL) for preventing hidden encoder representation collapse.

Reference:
    Sun et al., "SADL: On the Demand-Supply Geometry of Representation Collapse",
    arXiv:2611.21596, 2026.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.registries.instances import LOSSES


@LOSSES.register_module()
class SadlLoss(nn.Module):
    """One-sided encoder supply regularizer comparing demand q (from Z) to supply k (from H).

    Computes:
        q = q_reg * q_exc                      (demand from stop-gradient output Z)
        k = min(k_exc, k_tr)                   (supply retained and transmitted by encoder H)
        L = [log(q + eps) - log(k + eps)]_+^2  (strictly zero when k >= q)
    """

    def __init__(
        self,
        eps: float = 1e-6,
        ridge: float = 1e-3,
    ) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        if ridge <= 0.0:
            raise ValueError(f"ridge must be positive, got {ridge}.")

        self.eps = eps
        self.ridge = ridge

    @staticmethod
    def _pool_tokens(x: torch.Tensor, name: str) -> torch.Tensor:
        """Accept ``(B, D)`` or ``(B, N, D)`` tensors and pool token dimension to ``(B, D)``."""
        if x.ndim == 2:
            return x  # (B, D)
        if x.ndim == 3:
            return x.mean(dim=1)  # (B, D)
        raise ValueError(f"{name} must be 2D (B, D) or 3D (B, N, D), got {tuple(x.shape)}.")

    def forward(
        self,
        encoder_h: torch.Tensor,
        projector_z: torch.Tensor,
        reg_loss: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute one-sided encoder supply loss from encoder ``H`` and detached target ``Z``."""
        h = self._pool_tokens(encoder_h, "encoder_h")  # (B, D_h)
        z = self._pool_tokens(projector_z.detach(), "projector_z")  # (B, D_z)

        if h.shape[0] != z.shape[0]:
            raise ValueError(
                f"Batch size mismatch between encoder_h ({h.shape[0]}) and projector_z ({z.shape[0]})."
            )

        b = h.shape[0]
        device = h.device
        dtype = h.dtype
        if b < 2:
            zero = torch.zeros((), device=device, dtype=dtype)
            return {"loss": zero, "demand_q": zero, "supply_k": zero, "k_exc": zero, "k_tr": zero}

        # 1. Center representations across the batch (use float32 for stable Gram solves).
        h_f = h.float()  # (B, D_h)
        z_f = z.float()  # (B, D_z)
        h_c = h_f - h_f.mean(dim=0, keepdim=True)  # (B, D_h)
        z_c = z_f - z_f.mean(dim=0, keepdim=True)  # (B, D_z)

        d_h = h_c.shape[-1]
        d_z = z_c.shape[-1]
        denom = float(b - 1)

        # 2. Demand q = q_reg * q_exc read from detached output Z.
        q_exc = (z_c.pow(2).sum(dim=-1).mean() / d_z + self.eps).sqrt()  # scalar ()
        if reg_loss is not None:
            q_reg = torch.exp(-reg_loss.detach().float().clamp_min(0.0))  # scalar () in (0, 1]
        else:
            q_reg = torch.ones((), device=device, dtype=torch.float32)  # scalar ()
        q = q_reg * q_exc  # scalar ()

        # 3. Supply k_exc: RMS batch excitation directly retained in encoder H (smooth floor keeps grads alive).
        k_exc = (h_c.pow(2).sum(dim=-1).mean() / d_h + self.eps).sqrt()  # scalar ()

        # 4. Supply k_tr: canonical-correlation transmission from H to Z via regularized Gram matrices.
        g_h = (h_c @ h_c.T) / denom  # (B, B)
        g_z = (z_c @ z_c.T) / denom  # (B, B)
        eye = torch.eye(b, device=device, dtype=torch.float32)  # (B, B)
        r_h = torch.linalg.solve(g_h + self.ridge * eye, g_h)  # (B, B)
        r_z = torch.linalg.solve(g_z + self.ridge * eye, g_z)  # (B, B)
        tr_ratio = ((r_h * r_z).sum() / (torch.trace(r_z) + self.eps)).clamp(0.0, 1.0)  # scalar ()
        k_tr = k_exc * tr_ratio  # scalar ()

        # 5. One-sided log-deficit hinge: strictly zero when supply meets or exceeds demand.
        k = torch.minimum(k_exc, k_tr)  # scalar ()
        deficit = F.relu(torch.log(q + self.eps) - torch.log(k + self.eps))  # scalar ()
        loss = deficit.pow(2).to(dtype=dtype)  # scalar ()

        return {
            "loss": loss,
            "demand_q": q.to(dtype=dtype),
            "supply_k": k.to(dtype=dtype),
            "k_exc": k_exc.to(dtype=dtype),
            "k_tr": k_tr.to(dtype=dtype),
        }
