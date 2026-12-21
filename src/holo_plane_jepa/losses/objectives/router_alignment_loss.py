"""Router probability alignment loss against candidate-to-target cosine similarity."""

import torch
import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.core.registries import LOSSES


@LOSSES.register()
class RouterAlignmentLoss(BaseLoss):
    """Aligns scene-level ``(B, M)`` or per-token ``(B, N, M)`` router probabilities."""

    VALID_MODES = ("none", "soft_kl", "top1_mse")

    def __init__(
        self,
        align_mode: str = "soft_kl",
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        if align_mode not in self.VALID_MODES:
            raise ValueError(f"Invalid align_mode: {align_mode!r}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        self.align_mode = align_mode
        self.temperature = temperature

    def _compute_loss(
        self,
        probs: Tensor,
        sim: Tensor,
        sim_pct: Tensor,
        best_idx: Tensor,
    ) -> Tensor:
        if self.align_mode == "soft_kl":
            sim_dist = torch.softmax(sim / self.temperature, dim=-1)  # (N_rows, M)
            return F.kl_div(torch.log(probs + 1e-8), sim_dist, reduction="batchmean")
        if self.align_mode == "top1_mse":
            best_sim_pct = sim_pct.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)  # (N_rows,)
            max_prob = probs.max(dim=-1).values  # (N_rows,)
            return F.cross_entropy(torch.log(probs + 1e-8), best_idx) + F.mse_loss(
                max_prob, best_sim_pct
            )
        return torch.zeros((), device=probs.device)

    def forward(
        self,
        mode_preds: Tensor,
        router_probs: Tensor,
        target_modes: Tensor,
    ) -> dict[str, Tensor]:
        """Return alignment loss, max similarity percentage, and max router probability."""
        # Step 1: compute cosine similarity between predicted modes and targets.
        if router_probs.ndim == 3:
            sim_raw = F.cosine_similarity(mode_preds, target_modes, dim=-1).permute(0, 2, 1)
            sim = sim_raw.detach().reshape(-1, sim_raw.shape[-1])  # (B*N_tgt, M)
            probs = router_probs.reshape(-1, router_probs.shape[-1])  # (B*N_tgt, M)
        else:
            sim_raw = F.cosine_similarity(mode_preds, target_modes, dim=-1).mean(dim=-1)
            sim = sim_raw.detach()  # (B, M)
            probs = router_probs  # (B, M)

        # Step 2: rescale cosine similarity to [0, 1] and select best mode per row.
        sim_pct = (sim + 1.0) * 0.5  # (N_rows, M)
        best_idx = sim.argmax(dim=-1)  # (N_rows,)

        # Step 3: compute alignment objective and summary diagnostics.
        loss = self._compute_loss(probs, sim, sim_pct, best_idx)  # scalar ()
        return {
            "loss": loss,
            "sim_max": sim_pct.max(dim=-1).values.mean(),
            "prob_max": probs.max(dim=-1).values.mean(),
        }
