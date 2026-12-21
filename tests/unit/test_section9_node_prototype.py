"""Unit and numerical parity tests for the Section 9 single-model node-graph prototype.

Covers:
1. Exact numerical parity between ``JepaModel`` and ``ConfigGraphModel`` loaded from
   ``configs/models/jepa_node_prototype.yaml`` via ``GraphCheckpointMapper``.
2. ``repeat`` and ``share_weights`` semantics on ``TransformerBlock`` nodes,
   including parameter identity, forward output shape, and gradient flow.
3. Validation error diagnostics (``KeyError``, ``ValueError``, and Pydantic
   ``ValidationError``) naming the offending ``<graph>.<node>`` path.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.graph_builder import ConfigGraphModel
from holo_plane_jepa.core.graph_checkpoint_mapper import GraphCheckpointMapper
from holo_plane_jepa.core.registries import MODELS
from holo_plane_jepa.core.schemas.node_graph_config import NodeGraphConfig


def _make_fixed_jepa_inputs(seed: int = 123) -> tuple[Tensor, Tensor, Tensor]:
    """Generate deterministic small CPU inputs ``(images, ctx_idx, tgt_idx)`` for 64x64 ViT."""
    gen = torch.Generator().manual_seed(seed)
    images = torch.randn(2, 3, 64, 64, generator=gen, dtype=torch.float32)
    perms = torch.stack([torch.randperm(64, generator=gen) for _ in range(2)], dim=0)
    ctx_idx = perms[:, :32].contiguous()
    tgt_idx = perms[:, 32:].contiguous()
    return images, ctx_idx, tgt_idx


def _extract_pred_latents(output: Any) -> Tensor:
    """Extract ``pred_latents`` from either a dict or structured model output."""
    if isinstance(output, dict):
        return output["pred_latents"]
    return output.pred_latents


def test_jepa_node_prototype_matches_jepa_model_exact_parity() -> None:
    """Verify Section 9 prototype numerical parity against legacy ``JepaModel``.

    Checks:
        - ``docs/refactor_map.md`` Section 6 step 4 (Section 9 Prototype Gate):
          ``JepaModel`` built from ``configs/experiments/jepa_smoke_test.yaml`` and
          ``ConfigGraphModel.from_yaml("configs/models/jepa_node_prototype.yaml")``
          with weights mapped via ``GraphCheckpointMapper.map_jepa_to_graph``
          load cleanly with ``strict=True`` and match on ``pred_latents``.
        - Tolerance: ``atol=1e-6, rtol=0.0`` and exact ``0.0`` max absolute
          difference because both execute identical float32 tensor operations in
          ``.eval()`` mode on deterministic CPU inputs without dropout.
    """
    torch.manual_seed(42)
    cfg = ConfigLoader().load("configs/experiments/jepa_smoke_test.yaml")
    jepa_model = build_from_cfg(cfg["model"], MODELS)
    jepa_model.eval()

    graph_model = ConfigGraphModel.from_yaml("configs/models/jepa_node_prototype.yaml")
    mapped_state = GraphCheckpointMapper.map_jepa_to_graph(jepa_model.state_dict())
    incompatible = graph_model.load_state_dict(mapped_state, strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    graph_model.eval()

    images, ctx_idx, tgt_idx = _make_fixed_jepa_inputs(seed=123)

    with torch.no_grad():
        jepa_out = jepa_model(images, context_indices=ctx_idx, target_indices=tgt_idx)
        graph_out = graph_model(
            images=images,
            context_indices=ctx_idx,
            target_indices=tgt_idx,
        )

    jepa_pred = _extract_pred_latents(jepa_out)
    graph_pred = graph_out["pred_latents"]

    assert graph_pred.shape == jepa_pred.shape
    max_diff = (graph_pred - jepa_pred).abs().max().item()
    assert torch.allclose(graph_pred, jepa_pred, atol=1e-6, rtol=0.0)
    assert max_diff == 0.0, f"Expected exact 0.0 parity on deterministic CPU, got {max_diff}"

    if isinstance(jepa_out, dict) and "context_latents" in jepa_out:
        ctx_diff = (graph_out["context_latents"] - jepa_out["context_latents"]).abs().max().item()
        assert ctx_diff == 0.0


def _build_repeated_transformer_graph(
    *,
    share_weights: bool,
    repeat: int = 3,
    embed_dim: int = 32,
    num_heads: int = 4,
) -> ConfigGraphModel:
    """Build a single-node ``TransformerBlock`` graph with configurable weight sharing."""
    cfg = NodeGraphConfig(
        name=f"repeat_graph_{'shared' if share_weights else 'unshared'}",
        inputs=["tokens"],
        nodes={
            "blocks": {
                "type": "TransformerBlock",
                "embed_dim": embed_dim,
                "num_heads": num_heads,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "repeat": repeat,
                "share_weights": share_weights,
                "inputs": {"x": "tokens"},
            }
        },
        outputs={"out": "blocks.output"},
    )
    return ConfigGraphModel(cfg)


def _get_node_copies(graph_model: ConfigGraphModel, node_name: str) -> list[nn.Module]:
    """Retrieve repeated child modules for a node from ``ConfigGraphModel``."""
    node_module = graph_model.nodes[node_name]
    if isinstance(node_module, nn.ModuleList):
        return list(node_module)
    return [node_module]


def test_config_graph_repeat_and_share_weights() -> None:
    """Verify ``repeat`` stacking with ``share_weights=False`` vs ``share_weights=True``.

    Checks:
        - Section 9 ``ConfigGraphModel`` repeat semantics:
          1. ``repeat=3, share_weights=False`` creates 3 distinct ``TransformerBlock``
             copies with distinct parameter identities (3x unique parameters).
          2. ``repeat=3, share_weights=True`` reuses the exact same parameter objects
             across all repeated applications (1x unique parameters).
          3. Forward output preserves shape ``(2, 10, 32)`` and backward pass
             propagates finite, non-zero gradients to inputs and all parameters.
    """
    torch.manual_seed(7)
    unshared_model = _build_repeated_transformer_graph(share_weights=False, repeat=3)
    torch.manual_seed(7)
    shared_model = _build_repeated_transformer_graph(share_weights=True, repeat=3)

    unshared_copies = _get_node_copies(unshared_model, "blocks")
    assert len(unshared_copies) == 3
    per_copy_param_ids = [{id(p) for p in copy.parameters()} for copy in unshared_copies]
    # All 3 copies must have completely disjoint parameter object identities.
    assert len(set().union(*per_copy_param_ids)) == sum(len(s) for s in per_copy_param_ids)

    single_model = _build_repeated_transformer_graph(share_weights=False, repeat=1)
    single_param_count = len(list(single_model.parameters()))
    single_numel = sum(p.numel() for p in single_model.parameters())

    unshared_unique_ids = {id(p) for p in unshared_model.parameters()}
    shared_unique_ids = {id(p) for p in shared_model.parameters()}
    assert len(unshared_unique_ids) == 3 * single_param_count
    assert len(shared_unique_ids) == single_param_count
    assert sum(p.numel() for p in unshared_model.parameters()) == 3 * single_numel
    assert sum(p.numel() for p in shared_model.parameters()) == single_numel

    shared_copies = _get_node_copies(shared_model, "blocks")
    if len(shared_copies) == 3:
        first_ids = [id(p) for p in shared_copies[0].parameters()]
        for copy in shared_copies[1:]:
            assert [id(p) for p in copy.parameters()] == first_ids

    gen = torch.Generator().manual_seed(99)
    base_tokens = torch.randn(2, 10, 32, generator=gen, dtype=torch.float32)

    for model in (unshared_model, shared_model):
        model.train()
        tokens = base_tokens.clone().detach().requires_grad_(True)
        out = model(tokens=tokens)["out"]
        assert out.shape == (2, 10, 32)
        assert torch.isfinite(out).all()

        loss = out.pow(2).mean()
        loss.backward()

        assert tokens.grad is not None
        assert torch.isfinite(tokens.grad).all()
        assert tokens.grad.abs().max().item() > 0.0
        for param in model.parameters():
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()


def test_config_graph_validation_errors_name_node_path() -> None:
    """Verify invalid graph configs raise explicit errors naming ``<graph>.<node>``.

    Checks:
        - ``AGENTS.md`` Section 5.9 (explicit exception handling) & Section 9
          validation rules:
          1. Unknown node ``type`` raises ``KeyError`` mentioning ``<graph>.<node>``.
          2. Dependency cycle raises ``ValueError`` mentioning ``<graph>.<node>``.
          3. Missing input reference raises ``ValueError`` mentioning ``<graph>.<node>``.
          4. Unknown top-level key in ``NodeGraphConfig`` raises Pydantic
             ``ValidationError``.
    """
    unknown_type_cfg = NodeGraphConfig(
        name="bad_type_graph",
        inputs=["x"],
        nodes={
            "mystery_node": {
                "type": "NonExistentLayerXYZ",
                "inputs": {"x": "x"},
            }
        },
        outputs={"y": "mystery_node.output"},
    )
    with pytest.raises(KeyError) as type_exc:
        ConfigGraphModel(unknown_type_cfg)
    assert "bad_type_graph.mystery_node" in str(type_exc.value)

    cycle_cfg = NodeGraphConfig(
        name="cycle_graph",
        inputs=["x"],
        nodes={
            "node_a": {
                "type": "TransformerBlock",
                "embed_dim": 16,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "inputs": {"x": "node_b.output"},
            },
            "node_b": {
                "type": "TransformerBlock",
                "embed_dim": 16,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "inputs": {"x": "node_a.output"},
            },
        },
        outputs={"y": "node_a.output"},
    )
    with pytest.raises(ValueError) as cycle_exc:
        ConfigGraphModel(cycle_cfg)
    cycle_msg = str(cycle_exc.value)
    assert "cycle_graph.node_a" in cycle_msg or "cycle_graph.node_b" in cycle_msg

    missing_ref_cfg = NodeGraphConfig(
        name="missing_ref_graph",
        inputs=["x"],
        nodes={
            "ffn_node": {
                "type": "TransformerBlock",
                "embed_dim": 16,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
                "inputs": {"x": "does_not_exist"},
            }
        },
        outputs={"y": "ffn_node.output"},
    )
    with pytest.raises(ValueError) as ref_exc:
        ConfigGraphModel(missing_ref_cfg)
    assert "missing_ref_graph.ffn_node" in str(ref_exc.value)

    with pytest.raises(ValidationError):
        NodeGraphConfig(
            name="extra_key_graph",
            inputs=["x"],
            nodes={
                "ffn_node": {
                    "type": "TransformerBlock",
                    "embed_dim": 16,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                    "dropout": 0.0,
                    "inputs": {"x": "x"},
                }
            },
            outputs={"y": "ffn_node.output"},
            unexpected_top_level_key="forbidden",
        )
