"""Registered AdamW optimizer wrapper for config-driven training."""

from collections.abc import Iterable

import torch

from holo_plane_jepa.core.registries import OPTIMIZERS


@OPTIMIZERS.register("adamw")
@OPTIMIZERS.register("AdamWOptimizer")
class AdamWOptimizer(torch.optim.AdamW):
    """Thin registered subclass of ``torch.optim.AdamW``."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")
        super().__init__(params=params, lr=lr, weight_decay=weight_decay)
