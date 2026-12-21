"""Random equal-step layer freezing and target-sync scheduler for TPV-JEPA."""

import torch
from loguru import logger
from torch import nn

from holo_plane_jepa.core.registries import SCHEDULES
from holo_plane_jepa.training.schedules.layer_group_inspector import LayerGroupInspector


@SCHEDULES.register()
class LayerFreezeSchedule:
    """Rotates ``active_layers`` trainable groups every ``window_steps`` in shuffled equal cycles."""

    VALID_SCOPES = ("per_component", "global")
    VALID_TARGET_MODES = ("independent", "matched", "all")

    def __init__(
        self,
        model: nn.Module,
        active_layers: int = 2,
        window_steps: int = 10,
        scope: str = "per_component",
        target_mode: str = "independent",
        seed: int = 42,
    ) -> None:
        if active_layers <= 0:
            raise ValueError(f"active_layers must be positive, got {active_layers}.")
        if window_steps <= 0:
            raise ValueError(f"window_steps must be positive, got {window_steps}.")
        if scope not in self.VALID_SCOPES:
            raise ValueError(f"Invalid scope {scope!r}; expected one of {self.VALID_SCOPES}.")
        if target_mode not in self.VALID_TARGET_MODES:
            raise ValueError(
                f"Invalid target_mode {target_mode!r}; expected one of {self.VALID_TARGET_MODES}."
            )

        self.active_layers = active_layers
        self.window_steps = window_steps
        self.scope = scope
        self.target_mode = target_mode
        self._rng = torch.Generator().manual_seed(seed)

        enc_groups, pred_groups, tgt_pairs = LayerGroupInspector.extract_all(model)
        self._encoder_groups = enc_groups
        self._predictor_groups = pred_groups
        self._online_groups: dict[str, list[nn.Parameter]] = {**enc_groups, **pred_groups}
        self._target_pairs = tgt_pairs
        self._target_enc_names = [n for n in enc_groups if n in tgt_pairs]
        self._target_pred_names = [n for n in pred_groups if n in tgt_pairs]
        self._queues: dict[str, list[str]] = {}
        self._window_cache: dict[tuple[str, int], list[str]] = {}
        self._last_active_names: list[str] = []

        logger.info(
            "Initialized LayerFreezeSchedule(active_layers={}, window_steps={}, scope={}, target_mode={}, "
            "enc_groups={}, pred_groups={}, target_groups={})",
            active_layers,
            window_steps,
            scope,
            target_mode,
            len(self._encoder_groups),
            len(self._predictor_groups),
            len(self._target_pairs),
        )

    def _get_window_names(self, key: str, pool_names: list[str], window_idx: int) -> list[str]:
        cache_key = (key, window_idx)
        if cache_key in self._window_cache:
            return self._window_cache[cache_key]

        queue = self._queues.setdefault(key, [])
        k_eff = min(self.active_layers, len(pool_names))
        chosen: list[str] = []
        while len(chosen) < k_eff:
            if not queue:
                perm = torch.randperm(len(pool_names), generator=self._rng).tolist()
                queue.extend(pool_names[i] for i in perm)
            pick_idx = next((idx for idx, nm in enumerate(queue) if nm not in chosen), 0)
            chosen.append(queue.pop(pick_idx))
        self._window_cache[cache_key] = chosen
        return chosen

    def apply_online(self, step: int, model: nn.Module) -> list[str]:
        """Freeze inactive online layers and enable gradients only on active layers."""
        window_idx = step // self.window_steps
        if self.scope == "per_component":
            active_names = self._get_window_names(
                "online_enc", list(self._encoder_groups.keys()), window_idx
            ) + self._get_window_names("online_pred", list(self._predictor_groups.keys()), window_idx)
        else:
            active_names = self._get_window_names("online_global", list(self._online_groups.keys()), window_idx)

        for name, param in model.named_parameters():
            if not name.startswith("target_"):
                param.requires_grad_(False)
        for name in active_names:
            for param in self._online_groups[name]:
                param.requires_grad_(True)

        self._last_active_names = active_names
        return list(active_names)

    def active_online_params(self) -> list[nn.Parameter]:
        """Return online parameters active in the most recent window."""
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for name in self._last_active_names:
            for param in self._online_groups[name]:
                if id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    @torch.no_grad()
    def update_target(self, step: int, model: nn.Module) -> list[str]:
        """Update target layers according to ``target_mode`` (honoring ``model.use_ema``)."""
        if self.target_mode == "all":
            model.update_target_encoder()  # type: ignore[operator]
            return list(self._target_pairs.keys())

        window_idx = step // self.window_steps
        if self.target_mode == "matched":
            active_target = [n for n in self._last_active_names if n in self._target_pairs]
        elif self.scope == "per_component":
            active_target = self._get_window_names("target_enc", self._target_enc_names, window_idx) + (
                self._get_window_names("target_pred", self._target_pred_names, window_idx)
            )
        else:
            active_target = self._get_window_names("target_global", list(self._target_pairs.keys()), window_idx)

        momentum = float(getattr(model, "ema_momentum", 0.0)) if getattr(model, "use_ema", True) else 0.0
        for name in active_target:
            on_params, tgt_params = self._target_pairs[name]
            for on_p, tgt_p in zip(on_params, tgt_params, strict=True):
                tgt_p.data.mul_(momentum).add_(on_p.data, alpha=1.0 - momentum)
        return list(active_target)

    @staticmethod
    def unfreeze_online(model: nn.Module) -> None:
        """Restore ``requires_grad=True`` on all non-target parameters after training."""
        for name, param in model.named_parameters():
            if not name.startswith("target_"):
                param.requires_grad_(True)
