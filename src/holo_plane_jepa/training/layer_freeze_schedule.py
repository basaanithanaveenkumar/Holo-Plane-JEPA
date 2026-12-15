"""Random equal-step layer freezing and target-sync scheduler for TPV-JEPA."""

from loguru import logger
import torch
import torch.nn as nn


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

        enc_groups, pred_groups, tgt_pairs = self._extract_groups(model)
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

    @staticmethod
    def _collect_params(modules_and_params: list[nn.Module | nn.Parameter]) -> list[nn.Parameter]:
        """Collect unique trainable parameters from mixed modules/parameters."""
        seen: set[int] = set()
        out: list[nn.Parameter] = []
        for item in modules_and_params:
            params = [item] if isinstance(item, nn.Parameter) else list(item.parameters())
            for p in params:
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    @classmethod
    def _extract_encoder_groups(
        cls,
        backbone: nn.Module,
        view_lifter: nn.Module,
        embed_noise: nn.Module | None,
    ) -> dict[str, list[nn.Parameter]]:
        """Partition encoder backbone + view lifter into named block/layer groups."""
        groups: dict[str, list[nn.Parameter]] = {}

        stem_items: list[nn.Module | nn.Parameter] = []
        for attr in ("patch_embed", "pos_embed", "norm"):
            if hasattr(backbone, attr):
                stem_items.append(getattr(backbone, attr))
        stem_params = cls._collect_params(stem_items)
        if stem_params:
            groups["enc.backbone_stem"] = stem_params

        if hasattr(backbone, "blocks"):
            for i, blk in enumerate(backbone.blocks):
                params = cls._collect_params([blk])
                if params:
                    groups[f"enc.backbone_block_{i}"] = params

        lifter_stem_items: list[nn.Module | nn.Parameter] = []
        for attr in (
            "hw_queries",
            "dh_queries",
            "wd_queries",
            "cam_embed",
            "plane_pos_proj",
            "cam_pos_proj",
        ):
            if hasattr(view_lifter, attr):
                lifter_stem_items.append(getattr(view_lifter, attr))
        if embed_noise is not None:
            lifter_stem_items.append(embed_noise)
        lifter_stem = cls._collect_params(lifter_stem_items)
        if lifter_stem:
            groups["enc.lifter_stem"] = lifter_stem

        if hasattr(view_lifter, "cross_attns"):
            for i in range(len(view_lifter.cross_attns)):
                layer_items: list[nn.Module | nn.Parameter] = []
                for attr in ("cross_norms", "cross_attns", "self_norms", "self_attns", "ffn_norms", "ffns"):
                    if hasattr(view_lifter, attr):
                        layer_items.append(getattr(view_lifter, attr)[i])
                layer_params = cls._collect_params(layer_items)
                if layer_params:
                    groups[f"enc.lifter_layer_{i}"] = layer_params

        # Catch any leftover encoder params so nothing is silently omitted.
        assigned = {id(p) for plist in groups.values() for p in plist}
        leftover = [
            p
            for mod in ([backbone, view_lifter] + ([embed_noise] if embed_noise is not None else []))
            for p in mod.parameters()
            if id(p) not in assigned
        ]
        if leftover:
            groups["enc.other"] = leftover
        return groups

    @classmethod
    def _extract_predictor_groups(
        cls,
        model: nn.Module,
        prefix: str = "",
    ) -> dict[str, list[nn.Parameter]]:
        """Partition predictors (and online matchers) into per-mode / per-block groups."""
        groups: dict[str, list[nn.Parameter]] = {}
        for plane in ("hw", "dh", "wd"):
            pred_attr = f"{prefix}predictor_{plane}"
            if not hasattr(model, pred_attr):
                continue
            pred = getattr(model, pred_attr)
            matcher_attr = f"matcher_{plane}" if prefix == "" else None
            matcher = getattr(model, matcher_attr) if matcher_attr and hasattr(model, matcher_attr) else None

            if hasattr(pred, "mode_predictors"):
                router_items: list[nn.Module | nn.Parameter] = [pred.router]
                if matcher is not None:
                    router_items.append(matcher)
                groups[f"pred.{plane}_router"] = cls._collect_params(router_items)
                for m, mode_pred in enumerate(pred.mode_predictors):
                    groups[f"pred.{plane}_mode_{m}"] = cls._collect_params([mode_pred])
            else:
                stem_items: list[nn.Module | nn.Parameter] = []
                for attr in ("input_proj", "mask_token", "plane_embed", "pos_embed", "norm", "output_proj"):
                    if hasattr(pred, attr):
                        stem_items.append(getattr(pred, attr))
                stem_params = cls._collect_params(stem_items)
                if stem_params:
                    groups[f"pred.{plane}_stem"] = stem_params
                if hasattr(pred, "blocks"):
                    for i, blk in enumerate(pred.blocks):
                        groups[f"pred.{plane}_block_{i}"] = cls._collect_params([blk])

            assigned = {id(p) for k, plist in groups.items() if k.startswith(f"pred.{plane}_") for p in plist}
            leftover = [p for p in pred.parameters() if id(p) not in assigned]
            if leftover:
                groups[f"pred.{plane}_other"] = leftover
        return groups

    @classmethod
    def _extract_groups(
        cls,
        model: nn.Module,
    ) -> tuple[
        dict[str, list[nn.Parameter]],
        dict[str, list[nn.Parameter]],
        dict[str, tuple[list[nn.Parameter], list[nn.Parameter]]],
    ]:
        """Build online encoder groups, online predictor groups, and target sync pairs."""
        enc_groups = cls._extract_encoder_groups(
            model.backbone,
            model.view_lifter,
            getattr(model, "embed_noise", None),
        )
        pred_groups = cls._extract_predictor_groups(model, prefix="")

        tgt_enc = cls._extract_encoder_groups(
            model.target_backbone,
            model.target_view_lifter,
            getattr(model, "target_embed_noise", None),
        )
        tgt_pred = cls._extract_predictor_groups(model, prefix="target_")
        tgt_all = {**tgt_enc, **tgt_pred}

        tgt_pairs: dict[str, tuple[list[nn.Parameter], list[nn.Parameter]]] = {}
        online_all = {**enc_groups, **pred_groups}
        for name, tgt_params in tgt_all.items():
            # Strip online-only matcher parameters so lengths match mirrored target modules.
            on_params = [
                p
                for p in online_all[name]
                if not any(
                    hasattr(model, f"matcher_{pl}")
                    and any(p is mp for mp in getattr(model, f"matcher_{pl}").parameters())
                    for pl in ("hw", "dh", "wd")
                )
            ]
            if len(on_params) == len(tgt_params):
                tgt_pairs[name] = (on_params, tgt_params)
        return enc_groups, pred_groups, tgt_pairs

    def _get_window_names(self, key: str, pool_names: list[str], window_idx: int) -> list[str]:
        """Return cached or freshly popped ``active_layers`` group names for ``window_idx``."""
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
            # Pick first queued layer not yet in this window so every layer gets equal turns.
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
            ) + self._get_window_names(
                "online_pred", list(self._predictor_groups.keys()), window_idx
            )
        else:
            active_names = self._get_window_names(
                "online_global", list(self._online_groups.keys()), window_idx
            )

        for name, p in model.named_parameters():
            if not name.startswith("target_"):
                p.requires_grad_(False)

        for name in active_names:
            for p in self._online_groups[name]:
                p.requires_grad_(True)

        self._last_active_names = active_names
        return list(active_names)

    def active_online_params(self) -> list[nn.Parameter]:
        """Return the list of online parameters active in the most recent window."""
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for name in self._last_active_names:
            for p in self._online_groups[name]:
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    @torch.no_grad()
    def update_target(self, step: int, model: nn.Module) -> list[str]:
        """Update target layers according to ``target_mode`` (honoring ``model.use_ema``)."""
        if self.target_mode == "all":
            model.update_target_encoder()
            return list(self._target_pairs.keys())

        window_idx = step // self.window_steps
        if self.target_mode == "matched":
            active_target = [n for n in self._last_active_names if n in self._target_pairs]
        elif self.scope == "per_component":
            active_target = (
                self._get_window_names("target_enc", self._target_enc_names, window_idx)
                + self._get_window_names("target_pred", self._target_pred_names, window_idx)
            )
        else:
            active_target = self._get_window_names(
                "target_global", list(self._target_pairs.keys()), window_idx
            )

        m = model.ema_momentum if getattr(model, "use_ema", True) else 0.0
        for name in active_target:
            on_params, tgt_params = self._target_pairs[name]
            for on_p, tgt_p in zip(on_params, tgt_params, strict=True):
                tgt_p.data.mul_(m).add_(on_p.data, alpha=1.0 - m)
        return list(active_target)

    @staticmethod
    def unfreeze_online(model: nn.Module) -> None:
        """Restore ``requires_grad=True`` on all non-target parameters after training."""
        for name, p in model.named_parameters():
            if not name.startswith("target_"):
                p.requires_grad_(True)
