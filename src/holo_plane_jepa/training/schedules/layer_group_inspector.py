"""Extracts named encoder, predictor, and target parameter groups for layer scheduling."""

from torch import nn


class LayerGroupInspector:
    """Partitions TPV-JEPA encoder, predictor, and target modules into aligned parameter groups."""

    @staticmethod
    def collect_params(modules_and_params: list[nn.Module | nn.Parameter]) -> list[nn.Parameter]:
        """Collect unique parameters from a mixed list of modules and parameters."""
        seen: set[int] = set()
        out: list[nn.Parameter] = []
        for item in modules_and_params:
            params = [item] if isinstance(item, nn.Parameter) else list(item.parameters())
            for param in params:
                if id(param) not in seen:
                    seen.add(id(param))
                    out.append(param)
        return out

    @classmethod
    def extract_encoder_groups(
        cls,
        backbone: nn.Module,
        view_lifter: nn.Module,
        embed_noise: nn.Module | None,
    ) -> dict[str, list[nn.Parameter]]:
        """Partition encoder backbone + view lifter into named block/layer groups."""
        groups: dict[str, list[nn.Parameter]] = {}
        stem = cls.collect_params([getattr(backbone, a) for a in ("patch_embed", "pos_embed", "norm") if hasattr(backbone, a)])
        if stem:
            groups["enc.backbone_stem"] = stem

        if hasattr(backbone, "blocks"):
            for i, blk in enumerate(backbone.blocks):  # type: ignore[arg-type]
                params = cls.collect_params([blk])
                if params:
                    groups[f"enc.backbone_block_{i}"] = params

        lifter_items: list[nn.Module | nn.Parameter] = [
            getattr(view_lifter, a)
            for a in ("hw_queries", "dh_queries", "wd_queries", "cam_embed", "plane_pos_proj", "cam_pos_proj")
            if hasattr(view_lifter, a)
        ]
        if embed_noise is not None:
            lifter_items.append(embed_noise)
        lifter_stem = cls.collect_params(lifter_items)
        if lifter_stem:
            groups["enc.lifter_stem"] = lifter_stem

        if hasattr(view_lifter, "cross_attns"):
            for i in range(len(view_lifter.cross_attns)):  # type: ignore[arg-type]
                items = [
                    getattr(view_lifter, a)[i]
                    for a in ("cross_norms", "cross_attns", "self_norms", "self_attns", "ffn_norms", "ffns")
                    if hasattr(view_lifter, a)
                ]
                layer_params = cls.collect_params(items)
                if layer_params:
                    groups[f"enc.lifter_layer_{i}"] = layer_params

        assigned = {id(p) for plist in groups.values() for p in plist}
        mods = [backbone, view_lifter] + ([embed_noise] if embed_noise is not None else [])
        leftover = [p for mod in mods for p in mod.parameters() if id(p) not in assigned]
        if leftover:
            groups["enc.other"] = leftover
        return groups

    @classmethod
    def extract_predictor_groups(
        cls,
        model: nn.Module,
        prefix: str = "",
    ) -> dict[str, list[nn.Parameter]]:
        """Partition predictors (and online matchers) into per-mode or per-block groups."""
        groups: dict[str, list[nn.Parameter]] = {}
        for plane in ("hw", "dh", "wd"):
            pred_attr = f"{prefix}predictor_{plane}"
            if not hasattr(model, pred_attr):
                continue
            pred = getattr(model, pred_attr)
            matcher = getattr(model, f"matcher_{plane}", None) if prefix == "" else None
            if hasattr(pred, "mode_predictors"):
                router_items: list[nn.Module | nn.Parameter] = [pred.router]
                if matcher is not None:
                    router_items.append(matcher)
                groups[f"pred.{plane}_router"] = cls.collect_params(router_items)
                for m, mode_pred in enumerate(pred.mode_predictors):
                    groups[f"pred.{plane}_mode_{m}"] = cls.collect_params([mode_pred])
            else:
                stem_items = [getattr(pred, a) for a in ("input_proj", "mask_token", "plane_embed", "pos_embed", "norm", "output_proj") if hasattr(pred, a)]
                stem_params = cls.collect_params(stem_items)
                if stem_params:
                    groups[f"pred.{plane}_stem"] = stem_params
                if hasattr(pred, "blocks"):
                    for i, blk in enumerate(pred.blocks):
                        groups[f"pred.{plane}_block_{i}"] = cls.collect_params([blk])

            assigned = {id(p) for k, plist in groups.items() if k.startswith(f"pred.{plane}_") for p in plist}
            leftover = [p for p in pred.parameters() if id(p) not in assigned]
            if leftover:
                groups[f"pred.{plane}_other"] = leftover
        return groups

    @classmethod
    def extract_all(
        cls,
        model: nn.Module,
    ) -> tuple[
        dict[str, list[nn.Parameter]],
        dict[str, list[nn.Parameter]],
        dict[str, tuple[list[nn.Parameter], list[nn.Parameter]]],
    ]:
        """Build online encoder groups, online predictor groups, and target sync pairs."""
        enc = cls.extract_encoder_groups(model.backbone, model.view_lifter, getattr(model, "embed_noise", None))  # type: ignore[arg-type]
        pred = cls.extract_predictor_groups(model, prefix="")
        tgt_enc = cls.extract_encoder_groups(model.target_backbone, model.target_view_lifter, getattr(model, "target_embed_noise", None))  # type: ignore[arg-type]
        tgt_pred = cls.extract_predictor_groups(model, prefix="target_")

        tgt_pairs: dict[str, tuple[list[nn.Parameter], list[nn.Parameter]]] = {}
        online_all = {**enc, **pred}
        for name, tgt_params in {**tgt_enc, **tgt_pred}.items():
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
        return enc, pred, tgt_pairs
