"""Section 9 config-driven DAG executor for registered LAYERS and BLOCKS nodes.

Prototype validated against JepaModel before migrating additional models.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from torch import Tensor, nn

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import BLOCKS, LAYERS, LOSSES
from holo_plane_jepa.core.schemas.node_graph_config import NodeGraphConfig


class ConfigGraphModel(nn.Module):
    """Executes a validated YAML node graph of registered modules with optional repeat stacking."""

    def __init__(self, graph_cfg: NodeGraphConfig) -> None:
        super().__init__()
        self.graph_name = graph_cfg.name
        self.graph_inputs = list(graph_cfg.inputs)
        self.graph_outputs = dict(graph_cfg.outputs)
        self.node_specs: dict[str, dict[str, Any]] = {}
        self.nodes = nn.ModuleDict()

        for node_name, raw_spec in graph_cfg.nodes.items():
            spec = deepcopy(raw_spec)
            node_inputs = spec.pop("inputs", None)
            if not isinstance(node_inputs, dict) or not node_inputs:
                raise ValueError(f"{self.graph_name}.{node_name}: 'inputs' must be a non-empty mapping.")
            repeat = int(spec.pop("repeat", 1))
            share_weights = bool(spec.pop("share_weights", False))
            if repeat < 1:
                raise ValueError(f"{self.graph_name}.{node_name}: repeat must be >= 1, got {repeat}.")
            node_type = spec.get("type")
            if not isinstance(node_type, str):
                raise TypeError(f"{self.graph_name}.{node_name}: missing string 'type'.")

            registry = self._resolve_registry(node_type, f"{self.graph_name}.{node_name}")
            if repeat == 1:
                self.nodes[node_name] = build_from_cfg(spec, registry)
            elif share_weights:
                shared = build_from_cfg(spec, registry)
                self.nodes[node_name] = nn.ModuleList([shared for _ in range(repeat)])
            else:
                self.nodes[node_name] = nn.ModuleList([build_from_cfg(spec, registry) for _ in range(repeat)])
            self.node_specs[node_name] = {"inputs": node_inputs, "repeat": repeat}

        self.execution_order = self._topological_order()
        self._validate_outputs()

    @staticmethod
    def _resolve_registry(type_name: str, node_path: str) -> Any:
        for reg in (BLOCKS, LAYERS, LOSSES):
            if type_name in reg:
                return reg
        raise KeyError(f"{node_path}: unknown component type '{type_name}' across BLOCKS/LAYERS/LOSSES.")

    def _topological_order(self) -> list[str]:
        deps: dict[str, set[str]] = {}
        known_inputs = set(self.graph_inputs)
        for node_name, meta in self.node_specs.items():
            node_deps: set[str] = set()
            for src_ref in meta["inputs"].values():
                if src_ref in known_inputs:
                    continue
                if "." not in src_ref:
                    raise ValueError(f"{self.graph_name}.{node_name}: missing input '{src_ref}'.")
                src_node, _port = src_ref.split(".", 1)
                if src_node not in self.node_specs:
                    raise ValueError(f"{self.graph_name}.{node_name}: unknown source node '{src_node}'.")
                node_deps.add(src_node)
            deps[node_name] = node_deps

        order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit(node: str) -> None:
            if node in visited:
                return
            if node in visiting:
                raise ValueError(f"{self.graph_name}.{node}: cycle detected in model node graph.")
            visiting.add(node)
            for dep in deps[node]:
                _visit(dep)
            visiting.remove(node)
            visited.add(node)
            order.append(node)

        for node_name in self.node_specs:
            _visit(node_name)
        return order

    def _validate_outputs(self) -> None:
        known_inputs = set(self.graph_inputs)
        for out_name, ref in self.graph_outputs.items():
            if ref in known_inputs:
                continue
            if "." not in ref or ref.split(".", 1)[0] not in self.node_specs:
                raise ValueError(f"{self.graph_name}: output '{out_name}' references unknown '{ref}'.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ConfigGraphModel":
        """Load, validate against ``NodeGraphConfig``, and instantiate a node-graph model."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "model" in raw and "nodes" not in raw:
            raw = raw["model"]
        cfg = NodeGraphConfig.model_validate(raw)
        return cls(cfg)

    def _resolve_ref(self, ref: str, env: dict[str, Any], node_path: str) -> Any:
        if ref in env:
            return env[ref]
        if "." in ref:
            src_node, port = ref.split(".", 1)
            val = env[src_node]
            if isinstance(val, dict) and port in val:
                return val[port]
            if port == "output" and not isinstance(val, dict):
                return val
        raise KeyError(f"{node_path}: cannot resolve input reference '{ref}'.")

    def forward(self, **kwargs: Tensor) -> dict[str, Tensor]:
        """Execute validated node graph in topological order and return named output tensors."""
        # Step 1: bind declared graph inputs and verify none are missing.
        env: dict[str, Any] = {}
        for name in self.graph_inputs:
            if name not in kwargs:
                raise KeyError(f"{self.graph_name}: missing required graph input '{name}'.")
            env[name] = kwargs[name]

        # Step 2: run each registered node (or repeated chain) in topological order.
        for node_name in self.execution_order:
            node_path = f"{self.graph_name}.{node_name}"
            meta = self.node_specs[node_name]
            call_kwargs = {
                arg: self._resolve_ref(ref, env, node_path)
                for arg, ref in meta["inputs"].items()
            }
            mod = self.nodes[node_name]
            if meta["repeat"] == 1:
                env[node_name] = mod(**call_kwargs)
            elif isinstance(mod, nn.ModuleList):
                out: Any = None
                for idx, submod in enumerate(mod):
                    try:
                        out = submod(**call_kwargs)
                    except Exception as exc:
                        raise RuntimeError(f"{node_path}.{idx} failed: {exc}") from exc
                    if isinstance(out, dict):
                        for k in list(call_kwargs):
                            if k in out:
                                call_kwargs[k] = out[k]
                    elif len(call_kwargs) == 1:
                        only_key = next(iter(call_kwargs))
                        call_kwargs[only_key] = out
                env[node_name] = out

        # Step 3: collect declared graph outputs.
        return {
            out_name: self._resolve_ref(ref, env, self.graph_name)
            for out_name, ref in self.graph_outputs.items()
        }
