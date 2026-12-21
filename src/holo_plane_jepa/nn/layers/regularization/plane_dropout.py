"""Variable 1-to-2 Plane Dropout regularization for tri-plane world models."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class PlaneDropout(nn.Module):
    """Drops between ``min_drop`` and ``max_drop`` planes in training so 1..3 planes survive."""

    PLANE_ORDER = ("hw", "dh", "wd")
    plane_weights: torch.Tensor

    def __init__(
        self,
        embed_dim: int,
        drop_prob: float = 1.0,
        min_drop: int = 1,
        max_drop: int = 2,
        plane_probs: tuple[float, float, float] = (0.5, 0.25, 0.25),
    ) -> None:
        super().__init__()
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        if not 0 <= min_drop <= max_drop <= 2:
            raise ValueError(
                f"Require 0 <= min_drop <= max_drop <= 2 so at least 1 plane survives; "
                f"got min_drop={min_drop}, max_drop={max_drop}."
            )
        if len(plane_probs) != 3 or any(p < 0.0 for p in plane_probs) or sum(plane_probs) <= 0.0:
            raise ValueError(
                f"plane_probs must be 3 non-negative weights with positive sum, got {plane_probs}."
            )

        self.drop_prob = drop_prob
        self.min_drop = min_drop
        self.max_drop = max_drop
        weights = torch.tensor(plane_probs, dtype=torch.float32)
        self.register_buffer("plane_weights", weights / weights.sum())

        # Kept for backward-compatible parameter count / optional token replacement.
        self.dropped_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.dropped_token, std=0.02)

    def forward(
        self,
        planes: dict[str, torch.Tensor],
        forced_dropped: tuple[str, ...] | None = None,
    ) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
        """Drop 1..2 planes in training (or ``forced_dropped``); return updated dict and dropped names."""
        if forced_dropped is not None:
            if len(forced_dropped) > 2 or any(p not in self.PLANE_ORDER for p in forced_dropped):
                raise ValueError(f"Invalid forced_dropped planes: {forced_dropped}.")
            dropped_names = tuple(forced_dropped)
        elif not self.training or self.drop_prob == 0.0 or self.max_drop == 0:
            return planes, ()
        else:
            should_drop = bool(
                torch.rand(1, device=self.plane_weights.device).item() < self.drop_prob
            )
            if not should_drop:
                return planes, ()

            num_drop = int(
                torch.randint(
                    self.min_drop,
                    self.max_drop + 1,
                    (1,),
                    device=self.plane_weights.device,
                ).item()
            )
            if num_drop == 0:
                return planes, ()

            drop_indices = torch.multinomial(
                self.plane_weights,
                num_samples=num_drop,
                replacement=False,
            )
            dropped_names = tuple(self.PLANE_ORDER[int(i)] for i in drop_indices.tolist())

        updated: dict[str, torch.Tensor] = {}
        for name, tensor in planes.items():
            b, n_tokens, _ = tensor.shape  # (B, N_p, D)
            if name in dropped_names:
                updated[name] = self.dropped_token.expand(b, n_tokens, -1)  # (B, N_p, D)
            else:
                updated[name] = tensor  # (B, N_p, D)

        return updated, dropped_names
