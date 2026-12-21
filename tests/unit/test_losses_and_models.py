"""Unit, boundary, and config-build tests for Package 4 (`losses/`) and Package 5 (`nn/models/`).

Written strictly from `docs/refactor_map.md`, repo YAML configs under `configs/`,
and Package 4/5 AST `.pyi` stubs. Uses fixed seeds, small CPU tensors only, and no network.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch

from holo_plane_jepa.core import LOSSES, MODELS, ConfigLoader, build_from_cfg
from holo_plane_jepa.core.base.base_loss import BaseLoss
from holo_plane_jepa.losses.composite.tri_plane_jepa_loss import TriPlaneJepaLoss
from holo_plane_jepa.losses.objectives.differentiable_signed_matcher import (
    DifferentiableSignedMatcher,
)
from holo_plane_jepa.losses.objectives.relaxed_wta_loss import RelaxedWtaLoss
from holo_plane_jepa.losses.objectives.router_alignment_loss import RouterAlignmentLoss
from holo_plane_jepa.losses.objectives.smooth_l1_latent_loss import SmoothL1LatentLoss
from holo_plane_jepa.losses.regularizers.mode_diversity_loss import ModeDiversityLoss
from holo_plane_jepa.losses.regularizers.sigreg_loss import SigRegLoss
from holo_plane_jepa.nn.models import (
    JepaModel,
    TriPlaneJepaModel,
    VideoTriPlaneJepaModel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
LOSSES_DIR = REPO_ROOT / "src" / "holo_plane_jepa" / "losses"
NN_DIR = REPO_ROOT / "src" / "holo_plane_jepa" / "nn"
NN_MODELS_DIR = NN_DIR / "models"


def _resolve_imported_modules(py_file: Path, src_pkg_root: Path) -> list[str]:
    """Parse ONLY AST `Import`/`ImportFrom` nodes in ``py_file`` and resolve module names."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    rel_parts = py_file.relative_to(src_pkg_root).with_suffix("").parts
    pkg_parts = rel_parts if py_file.name == "__init__.py" else rel_parts[:-1]

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = pkg_parts[:-up] if up > 0 else pkg_parts
                base = ".".join(("holo_plane_jepa", *base_parts))
                target = f"{base}.{node.module}" if node.module else base
                imported.append(target)
                for alias in node.names:
                    imported.append(f"{target}.{alias.name}")
            elif node.module is not None:
                imported.append(node.module)
                for alias in node.names:
                    imported.append(f"{node.module}.{alias.name}")
    return imported


def test_all_seven_losses_registered_inherit_base_loss_and_build_via_cfg() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.3 and `losses/**/*.pyi`.

    All 7 losses (`SmoothL1LatentLoss`, `RelaxedWtaLoss`, `DifferentiableSignedMatcher`,
    `RouterAlignmentLoss`, `SigRegLoss`, `ModeDiversityLoss`, `TriPlaneJepaLoss`)
    must inherit `BaseLoss`, register in `LOSSES`, and build cleanly via `build_from_cfg`.
    """
    torch.manual_seed(42)
    loss_cfgs: list[tuple[dict[str, Any], type[BaseLoss]]] = [
        ({"type": "SmoothL1LatentLoss", "beta": 1.0}, SmoothL1LatentLoss),
        ({"type": "RelaxedWtaLoss", "epsilon": 0.05, "beta": 1.0}, RelaxedWtaLoss),
        (
            {
                "type": "DifferentiableSignedMatcher",
                "emb_dim": 32,
                "hidden_dim": 32,
                "prob_weight": 1.0,
                "tau": 1.0,
            },
            DifferentiableSignedMatcher,
        ),
        (
            {"type": "RouterAlignmentLoss", "align_mode": "soft_kl", "temperature": 0.1},
            RouterAlignmentLoss,
        ),
        ({"type": "SigRegLoss", "num_slices": 16, "num_knots": 9, "t_max": 3.0}, SigRegLoss),
        ({"type": "ModeDiversityLoss", "eps": 1e-6}, ModeDiversityLoss),
        (
            {
                "type": "TriPlaneJepaLoss",
                "matcher_mode": "signed",
                "similarity_align_mode": "soft_kl",
                "similarity_temp": 0.1,
            },
            TriPlaneJepaLoss,
        ),
    ]
    assert len(loss_cfgs) == 7
    for cfg, expected_cls in loss_cfgs:
        name = str(cfg["type"])
        assert name in LOSSES
        assert issubclass(expected_cls, BaseLoss)
        instance = build_from_cfg(cfg, LOSSES)
        assert isinstance(instance, expected_cls)
        assert isinstance(instance, BaseLoss)


def test_all_three_models_registered_and_build_from_yaml_configs() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4, 3.2 & 4 and `nn/models/*.pyi`.

    All 3 models (`JepaModel`, `TriPlaneJepaModel`, `VideoTriPlaneJepaModel`) must be
    registered in `MODELS` and build cleanly from their YAML configs under `configs/`.
    """
    torch.manual_seed(42)
    expected_by_type: dict[str, type[torch.nn.Module]] = {
        "JepaModel": JepaModel,
        "TriPlaneJepaModel": TriPlaneJepaModel,
        "VideoTriPlaneJepaModel": VideoTriPlaneJepaModel,
    }
    for key in expected_by_type:
        assert key in MODELS

    config_targets: list[tuple[str, str]] = [
        ("models/jepa_vit_tiny.yaml", "JepaModel"),
        ("experiments/jepa_smoke_test.yaml", "JepaModel"),
        ("models/tpv_jepa_tiny.yaml", "TriPlaneJepaModel"),
        ("models/tpv_jepa_router_tiny.yaml", "TriPlaneJepaModel"),
        ("models/tpv_jepa_granular_256.yaml", "TriPlaneJepaModel"),
        ("nano/tpv_jepa_256.yaml", "TriPlaneJepaModel"),
        ("base/tpv_jepa_256.yaml", "TriPlaneJepaModel"),
        ("master/tpv_jepa_256.yaml", "TriPlaneJepaModel"),
        ("smoke/tpv_jepa_smoke.yaml", "TriPlaneJepaModel"),
        ("experiments/tpv_jepa_smoke_test.yaml", "TriPlaneJepaModel"),
        ("experiments/tpv_jepa_router_collapse_probe.yaml", "TriPlaneJepaModel"),
        ("experiments/tpv_jepa_wta_long_probe.yaml", "TriPlaneJepaModel"),
        ("smoke/video_holo_jepa_smoke.yaml", "VideoTriPlaneJepaModel"),
    ]
    loader = ConfigLoader()
    seen_types: set[str] = set()
    for rel_path, model_type in config_targets:
        cfg = loader.load(CONFIGS_DIR / rel_path, validate=True)
        assert cfg["model"]["type"] == model_type
        model = build_from_cfg(cfg["model"], MODELS)
        assert isinstance(model, expected_by_type[model_type])
        seen_types.add(model_type)

    assert seen_types == set(expected_by_type.keys())


def test_strict_nn_and_losses_directory_structure() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4, 3.2 & 3.3: strict subfolder layout.

    - `src/holo_plane_jepa/nn/` has ONLY `layers`, `blocks`, `models` subfolders (+ `__init__.py`).
    - `src/holo_plane_jepa/losses/` has ONLY `objectives`, `regularizers`, `composite` subfolders (+ `__init__.py`).
    """
    nn_entries = {p.name: p for p in NN_DIR.iterdir() if p.name != "__pycache__"}
    assert set(nn_entries.keys()) == {"__init__.py", "layers", "blocks", "models"}
    assert nn_entries["__init__.py"].is_file()
    for sub in ("layers", "blocks", "models"):
        assert nn_entries[sub].is_dir()

    losses_entries = {p.name: p for p in LOSSES_DIR.iterdir() if p.name != "__pycache__"}
    assert set(losses_entries.keys()) == {"__init__.py", "objectives", "regularizers", "composite"}
    assert losses_entries["__init__.py"].is_file()
    for sub in ("objectives", "regularizers", "composite"):
        assert losses_entries[sub].is_dir()


def test_strict_import_boundaries_losses_and_nn_models_via_ast() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & `AGENTS.md`: AST import boundaries.

    Parses ONLY AST `Import`/`ImportFrom` nodes under `losses/` and `nn/models/` to verify:
    - Neither imports `training`, `evaluation`, `visualization`, `cli`, `data`, `datasets`, or `hub`.
    - `losses/` never imports `nn.models` or `models`.
    """
    src_pkg_root = REPO_ROOT / "src" / "holo_plane_jepa"
    losses_files = sorted(LOSSES_DIR.rglob("*.py"))
    models_files = sorted(NN_MODELS_DIR.rglob("*.py"))
    assert len(losses_files) >= 7
    assert len(models_files) >= 3

    forbidden_shared = (
        "holo_plane_jepa.training",
        "holo_plane_jepa.evaluation",
        "holo_plane_jepa.visualization",
        "holo_plane_jepa.cli",
        "holo_plane_jepa.data",
        "holo_plane_jepa.datasets",
        "holo_plane_jepa.hub",
    )
    forbidden_for_losses = forbidden_shared + (
        "holo_plane_jepa.nn.models",
        "holo_plane_jepa.models",
    )

    for py_file in losses_files:
        for mod in _resolve_imported_modules(py_file, src_pkg_root):
            assert not mod.startswith(forbidden_for_losses), (
                f"{py_file} imports forbidden module {mod}"
            )

    for py_file in models_files:
        for mod in _resolve_imported_modules(py_file, src_pkg_root):
            assert not mod.startswith(forbidden_shared), (
                f"{py_file} imports forbidden module {mod}"
            )


def test_smooth_l1_latent_loss_exact_values_errors_and_gradients() -> None:
    """Checks `smooth_l1_latent_loss.pyi`: hand-worked values, ValueError guards, and gradients.

    Tolerances:
    - Identical tensors -> 0.0 (`atol=1e-6`, float32).
    - Unit offset (|diff| = 1.0, beta = 1.0) -> |1.0| - 0.5*1.0 = 0.5 (`atol=1e-6`, float32).
    - Quadratic region (|diff| = 0.5, beta = 1.0) -> 0.5 * 0.5^2 / 1.0 = 0.125 (`atol=1e-6`, float32).
    """
    torch.manual_seed(42)
    criterion = SmoothL1LatentLoss(beta=1.0)

    target = torch.ones(2, 4, 8)
    loss_zero = criterion(target.clone(), target)
    assert loss_zero.ndim == 0
    assert torch.allclose(loss_zero, torch.tensor(0.0), atol=1e-6)

    pred_unit = torch.full((2, 4, 8), 2.0, requires_grad=True)
    loss_unit = criterion(pred_unit, target)
    assert torch.allclose(loss_unit, torch.tensor(0.5), atol=1e-6)

    loss_unit.backward()
    assert pred_unit.grad is not None
    assert torch.isfinite(pred_unit.grad).all()
    assert pred_unit.grad.abs().sum().item() > 0.0

    pred_quad = torch.full((2, 4, 8), 1.5)
    loss_quad = criterion(pred_quad, target)
    assert torch.allclose(loss_quad, torch.tensor(0.125), atol=1e-6)

    with pytest.raises(ValueError):
        criterion(torch.zeros(2, 4, 8), torch.zeros(2, 5, 8))

    with pytest.raises(ValueError):
        SmoothL1LatentLoss(beta=-0.5)


@pytest.mark.parametrize("router_shape", ["scene", "token"])
def test_router_alignment_loss_modes_shapes_and_gradients(router_shape: str) -> None:
    """Checks `router_alignment_loss.pyi`: scene `(B, M)` and token `(B, N, M)` inputs, all modes.

    Verifies `"none"` returns exact 0.0 (`atol=1e-6`), while `"soft_kl"` and `"top1_mse"`
    produce finite non-negative alignment losses with gradients flowing to `router_probs`.
    """
    torch.manual_seed(7)
    b, m, n, d = 2, 4, 6, 8
    mode_preds = torch.randn(b, m, n, d)
    # `target_modes` broadcasts `(B, 1, N, D)` or matches `(B, M, N, D)` against `mode_preds`.
    target_modes = torch.randn(b, 1, n, d)

    def _make_probs() -> torch.Tensor:
        if router_shape == "scene":
            logits = torch.randn(b, m, requires_grad=True)
        else:
            logits = torch.randn(b, n, m, requires_grad=True)
        probs = torch.softmax(logits, dim=-1)
        probs.retain_grad()
        return probs

    none_loss_fn = RouterAlignmentLoss(align_mode="none", temperature=0.1)
    out_none = none_loss_fn(mode_preds, _make_probs(), target_modes)
    assert torch.allclose(out_none["loss"], torch.tensor(0.0), atol=1e-6)
    assert torch.isfinite(out_none["sim_max"])
    assert torch.isfinite(out_none["prob_max"])

    for mode in ("soft_kl", "top1_mse"):
        loss_fn = RouterAlignmentLoss(align_mode=mode, temperature=0.1)
        probs = _make_probs()
        out = loss_fn(mode_preds, probs, target_modes)
        assert out["loss"].ndim == 0
        assert torch.isfinite(out["loss"])
        assert out["loss"].item() >= 0.0
        assert 0.0 <= out["sim_max"].item() <= 1.0 + 1e-5
        assert 0.0 <= out["prob_max"].item() <= 1.0 + 1e-5

        out["loss"].backward()
        assert probs.grad is not None
        assert torch.isfinite(probs.grad).all()
        assert probs.grad.abs().sum().item() > 0.0


def test_router_alignment_loss_invalid_mode_and_temperature_raise_value_error() -> None:
    """Checks `router_alignment_loss.pyi`: invalid `align_mode` or `temperature <= 0` raises `ValueError`."""
    with pytest.raises(ValueError):
        RouterAlignmentLoss(align_mode="invalid_mode", temperature=0.1)
    with pytest.raises(ValueError):
        RouterAlignmentLoss(align_mode="soft_kl", temperature=0.0)
    with pytest.raises(ValueError):
        RouterAlignmentLoss(align_mode="top1_mse", temperature=-0.2)


@pytest.mark.parametrize("router_shape", ["scene", "token"])
@pytest.mark.parametrize("align_mode", ["soft_kl", "top1_mse"])
def test_router_alignment_loss_similarity_directionality(
    router_shape: str,
    align_mode: str,
) -> None:
    """Checks `RouterAlignmentLoss.forward` positive similarity directionality.

    When mode 0 matches `target_modes` exactly (cosine sim = +1) and mode 1 is exact opposite
    (cosine sim = -1), assigning high router probability to mode 0 must yield strictly lower loss
    than assigning high probability to mode 1. Kills negated cosine similarity mutants.
    """
    torch.manual_seed(17)
    b, m, n, d = 2, 2, 4, 8
    target_modes = torch.randn(b, 1, n, d) + 0.5
    mode_preds = torch.stack([target_modes[:, 0], -target_modes[:, 0]], dim=1)
    assert mode_preds.shape == (b, m, n, d)

    good_pair = torch.tensor([0.95, 0.05], dtype=torch.float32)
    bad_pair = torch.tensor([0.05, 0.95], dtype=torch.float32)
    if router_shape == "scene":
        probs_good = good_pair.view(1, m).expand(b, m).clone()
        probs_bad = bad_pair.view(1, m).expand(b, m).clone()
    else:
        probs_good = good_pair.view(1, 1, m).expand(b, n, m).clone()
        probs_bad = bad_pair.view(1, 1, m).expand(b, n, m).clone()

    loss_fn = RouterAlignmentLoss(align_mode=align_mode, temperature=0.1)
    out_good = loss_fn(mode_preds, probs_good, target_modes)
    out_bad = loss_fn(mode_preds, probs_bad, target_modes)

    assert out_good["loss"].item() < out_bad["loss"].item()


def test_tri_plane_jepa_loss_forward_breakdown_and_gradients() -> None:
    """Checks `tri_plane_jepa_loss.pyi`: invalid `similarity_align_mode`, exact total formula, & grads.

    Verifies `outputs["loss"]` equals `(loss_hw + loss_dh + loss_wd)/3 + align_weight * loss_align
    + balance_loss_weight * loss_balance + sigreg_weight * loss_sigreg + mode_diversity_weight
    * loss_mode_div + infomax_loss_weight * loss_infomax`, and changing `align_weight` from `0.0`
    to `2.0` increases total loss by `2.0 * loss_align`. Tolerance: `atol=1e-6` (float32 sums).
    """
    torch.manual_seed(19)
    with pytest.raises(ValueError):
        TriPlaneJepaLoss(similarity_align_mode="unknown")

    criterion = TriPlaneJepaLoss(
        matcher_mode="wta",
        similarity_align_mode="soft_kl",
        similarity_temp=0.1,
        align_weight=0.5,
        balance_loss_weight=0.1,
        sigreg_weight=0.2,
        mode_diversity_weight=0.1,
        infomax_loss_weight=0.1,
    )
    wta = RelaxedWtaLoss(epsilon=0.05, beta=1.0)
    diversity = ModeDiversityLoss()

    b, m, n_tok, d = 2, 4, 6, 16
    plane_preds: dict[str, Any] = {}
    tgt_latents_by_plane: dict[str, torch.Tensor] = {}
    tgt_probs_by_plane: dict[str, torch.Tensor] = {}
    tgt_raw_by_plane: dict[str, torch.Tensor] = {}

    for plane in ("hw", "dh", "wd"):
        preds = torch.randn(b, m, n_tok, d, requires_grad=True)
        probs = torch.softmax(torch.randn(b, m), dim=-1)
        plane_preds[plane] = {
            "mode_preds": preds,
            "router_probs": probs,
            "balance_loss": torch.tensor(0.25),
            "infomax_loss": torch.tensor(0.1),
            "entropy": torch.tensor(0.9),
            "active_modes": torch.tensor(4.0),
        }
        tgt = torch.randn(b, n_tok, d)
        tgt_latents_by_plane[plane] = tgt
        tgt_probs_by_plane[plane] = torch.softmax(torch.randn(b, m), dim=-1)
        tgt_raw_by_plane[plane] = tgt

    loss_sigreg_val = torch.tensor(0.3)
    outputs: dict[str, Any] = {}
    res = criterion(
        plane_preds=plane_preds,
        tgt_latents_by_plane=tgt_latents_by_plane,
        tgt_probs_by_plane=tgt_probs_by_plane,
        tgt_raw_plane_by_plane=tgt_raw_by_plane,
        loss_sigreg=loss_sigreg_val,
        outputs=outputs,
        wta_loss=wta,
        mode_diversity=diversity,
    )
    assert torch.isfinite(res["loss"])
    for key in ("loss_align", "loss_balance", "loss_infomax"):
        assert key in res
        assert torch.isfinite(res[key])
    for plane in ("hw", "dh", "wd"):
        assert f"loss_{plane}" in res
        assert f"wta_best_idx_{plane}" in res

    criterion_no_reg = TriPlaneJepaLoss(
        matcher_mode="wta",
        similarity_align_mode="soft_kl",
        similarity_temp=0.1,
        align_weight=0.5,
        balance_loss_weight=0.1,
        sigreg_weight=0.0,
        mode_diversity_weight=0.0,
        infomax_loss_weight=0.1,
    )
    res_no_reg = criterion_no_reg(
        plane_preds=plane_preds,
        tgt_latents_by_plane=tgt_latents_by_plane,
        tgt_probs_by_plane=tgt_probs_by_plane,
        tgt_raw_plane_by_plane=tgt_raw_by_plane,
        loss_sigreg=torch.tensor(0.3),
        outputs={},
        wta_loss=wta,
        mode_diversity=diversity,
    )
    assert res["loss"].item() > res_no_reg["loss"].item()

    expected_total = (
        (res["loss_hw"] + res["loss_dh"] + res["loss_wd"]) / 3.0
        + 0.5 * res["loss_align"]
        + 0.1 * res["loss_balance"]
        + 0.2 * loss_sigreg_val
        + 0.1 * res["loss_mode_div"]
        + 0.1 * res["loss_infomax"]
    )
    assert torch.allclose(res["loss"], expected_total, atol=1e-6)

    criterion_align_0 = TriPlaneJepaLoss(
        matcher_mode="wta",
        similarity_align_mode="soft_kl",
        similarity_temp=0.1,
        align_weight=0.0,
        balance_loss_weight=0.1,
        sigreg_weight=0.2,
        mode_diversity_weight=0.1,
        infomax_loss_weight=0.1,
    )
    criterion_align_2 = TriPlaneJepaLoss(
        matcher_mode="wta",
        similarity_align_mode="soft_kl",
        similarity_temp=0.1,
        align_weight=2.0,
        balance_loss_weight=0.1,
        sigreg_weight=0.2,
        mode_diversity_weight=0.1,
        infomax_loss_weight=0.1,
    )
    res_align_0 = criterion_align_0(
        plane_preds=plane_preds,
        tgt_latents_by_plane=tgt_latents_by_plane,
        tgt_probs_by_plane=tgt_probs_by_plane,
        tgt_raw_plane_by_plane=tgt_raw_by_plane,
        loss_sigreg=torch.tensor(0.3),
        outputs={},
        wta_loss=wta,
        mode_diversity=diversity,
    )
    res_align_2 = criterion_align_2(
        plane_preds=plane_preds,
        tgt_latents_by_plane=tgt_latents_by_plane,
        tgt_probs_by_plane=tgt_probs_by_plane,
        tgt_raw_plane_by_plane=tgt_raw_by_plane,
        loss_sigreg=torch.tensor(0.3),
        outputs={},
        wta_loss=wta,
        mode_diversity=diversity,
    )
    assert res_align_2["loss_align"].item() > 0.0
    assert torch.allclose(res_align_0["loss_align"], res_align_2["loss_align"], atol=1e-6)
    assert torch.allclose(
        res_align_2["loss"] - res_align_0["loss"],
        2.0 * res_align_2["loss_align"],
        atol=1e-6,
    )

    res["loss"].backward()
    for plane in ("hw", "dh", "wd"):
        assert plane_preds[plane]["mode_preds"].grad is not None
