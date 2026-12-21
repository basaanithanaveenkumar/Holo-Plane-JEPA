"""Hybrid Muon + AdamW optimizer routing 2D matrices to Muon and non-2D tensors to AdamW."""

from collections.abc import Iterable
from typing import Any

import torch
from loguru import logger

from holo_plane_jepa.core.registries import OPTIMIZERS


@OPTIMIZERS.register("muon")
@OPTIMIZERS.register("MuonAdamWOptimizer")
class MuonAdamWOptimizer:
    """Applies ``torch.optim.Muon`` to 2D weights and ``AdamW`` to biases, norms, and ND embeds."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")

        self.lr = lr
        param_list = [p for p in params if p.requires_grad]
        self.muon_params: list[torch.nn.Parameter] = [p for p in param_list if p.ndim == 2]
        self.adamw_params: list[torch.nn.Parameter] = [p for p in param_list if p.ndim != 2]

        self.muon_opt = (
            torch.optim.Muon(
                self.muon_params,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                adjust_lr_fn=adjust_lr_fn,
            )
            if self.muon_params
            else None
        )
        self.adamw_opt = (
            torch.optim.AdamW(self.adamw_params, lr=lr, weight_decay=weight_decay)
            if self.adamw_params
            else None
        )
        logger.info(
            "Initialized MuonAdamWOptimizer(lr={}, weight_decay={}, muon_2d={}, adamw_other={})",
            lr,
            weight_decay,
            len(self.muon_params),
            len(self.adamw_params),
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients on both Muon and AdamW parameter groups."""
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        if self.adamw_opt is not None:
            self.adamw_opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        """Advance one optimization step across both 2D Muon and non-2D AdamW parameters."""
        if self.muon_opt is not None:
            self.muon_opt.step()
        if self.adamw_opt is not None:
            self.adamw_opt.step()

    def state_dict(self) -> dict[str, Any]:
        """Serialize Muon and AdamW optimizer states for checkpoint resume."""
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict() if self.adamw_opt is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore Muon and AdamW optimizer states from a checkpoint."""
        if self.muon_opt is not None and state.get("muon") is not None:
            self.muon_opt.load_state_dict(state["muon"])
        if self.adamw_opt is not None and state.get("adamw") is not None:
            self.adamw_opt.load_state_dict(state["adamw"])
