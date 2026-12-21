"""Unit and structure tests for ``metrics/``, ``data/``, and ``hub/``.

Generated strictly from ``docs/refactor_map.md`` and pkg67 AST stubs.
All numerical tests run on CPU with fixed seeds and no network access.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import DATASETS, LOADERS, METRICS, PROCESSORS
from holo_plane_jepa.data.datasets.bouncing_balls_3d_dataset import (
    BouncingBalls3DDataset,
)
from holo_plane_jepa.data.datasets.bouncing_balls_4d_video_dataset import (
    BouncingBalls4DVideoDataset,
)
from holo_plane_jepa.data.loaders.torch_data_loader_builder import (
    TorchDataLoaderBuilder,
)
from holo_plane_jepa.data.preprocessing.image_preprocessor import ImagePreprocessor
from holo_plane_jepa.hub.bridge_v2_streaming_dataset import BridgeV2StreamingDataset
from holo_plane_jepa.hub.droid_streaming_dataset import DroidStreamingDataset
from holo_plane_jepa.metrics.diagnostics.representation_metric import (
    RepresentationMetric,
)
from holo_plane_jepa.metrics.performance.throughput_metric import ThroughputMetric
from holo_plane_jepa.metrics.quality.plane_probe_metric import PlaneProbeMetric

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG_ROOT = REPO_ROOT / "src" / "holo_plane_jepa"
SRC_ROOT = REPO_ROOT / "src"


def _resolve_import_from(file_path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ``ast.ImportFrom`` node (including relative imports) to dotted module path."""
    if node.level == 0:
        return node.module or ""
    rel_parts = list(file_path.relative_to(SRC_ROOT).parent.parts)
    up = node.level - 1
    if up > len(rel_parts):
        base_parts: list[str] = []
    else:
        base_parts = rel_parts[: len(rel_parts) - up]
    if node.module:
        return ".".join(base_parts + [node.module])
    return ".".join(base_parts)


def _collect_imported_targets(file_path: Path) -> list[str]:
    """Parse ``file_path`` via AST and collect all imported dotted targets from Import/ImportFrom."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(file_path, node)
            if base:
                targets.append(base)
            for alias in node.names:
                if base:
                    targets.append(f"{base}.{alias.name}")
                else:
                    targets.append(alias.name)
    return targets


def test_metrics_and_data_directory_structure() -> None:
    """Spec Sec 2.4 & 3.4-3.5: metrics/ has ONLY quality/diagnostics/performance + __init__.py; no data/generation."""
    metrics_dir = SRC_PKG_ROOT / "metrics"
    assert metrics_dir.is_dir()

    subdirs = {
        p.name
        for p in metrics_dir.iterdir()
        if p.is_dir() and p.name != "__pycache__"
    }
    assert subdirs == {"quality", "diagnostics", "performance"}

    direct_files = {
        p.name
        for p in metrics_dir.iterdir()
        if p.is_file() and not p.name.endswith(".pyc")
    }
    assert direct_files == {"__init__.py"}

    assert not (SRC_PKG_ROOT / "data" / "generation").exists()


@pytest.mark.parametrize("subpackage", ["metrics", "data", "hub"])
def test_strict_import_boundaries_no_upper_layers(subpackage: str) -> None:
    """Spec Sec 2.4 & AGENTS.md: metrics/, data/, and hub/ never import training, evaluation, visualization, or cli."""
    forbidden_roots = (
        "holo_plane_jepa.training",
        "holo_plane_jepa.evaluation",
        "holo_plane_jepa.visualization",
        "holo_plane_jepa.cli",
    )
    pkg_dir = SRC_PKG_ROOT / subpackage
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_dir}"

    violations: list[str] = []
    for py_file in py_files:
        for target in _collect_imported_targets(py_file):
            for forbidden in forbidden_roots:
                if target == forbidden or target.startswith(f"{forbidden}."):
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} -> {target}")

    assert not violations, f"Forbidden upper-layer imports found: {violations}"


@pytest.mark.parametrize("subpackage", ["data", "hub"])
def test_data_and_hub_never_import_nn_models(subpackage: str) -> None:
    """Spec Sec 2.4 & AGENTS.md: data/ and hub/ never import nn/models."""
    forbidden_prefixes = (
        "holo_plane_jepa.nn.models",
        "holo_plane_jepa.models",
    )
    pkg_dir = SRC_PKG_ROOT / subpackage
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_dir}"

    violations: list[str] = []
    for py_file in py_files:
        for target in _collect_imported_targets(py_file):
            for forbidden in forbidden_prefixes:
                if target == forbidden or target.startswith(f"{forbidden}."):
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} -> {target}")

    assert not violations, f"Forbidden nn/models imports found: {violations}"


def test_metrics_registry_build_from_cfg() -> None:
    """Spec Sec 3.4: PlaneProbeMetric, RepresentationMetric, and ThroughputMetric build via METRICS."""
    probe = build_from_cfg(
        {"type": "PlaneProbeMetric", "probe_steps": 10, "probe_lr": 0.01},
        METRICS,
    )
    repr_metric = build_from_cfg({"type": "RepresentationMetric"}, METRICS)
    throughput = build_from_cfg({"type": "ThroughputMetric"}, METRICS)

    assert isinstance(probe, PlaneProbeMetric)
    assert isinstance(repr_metric, RepresentationMetric)
    assert isinstance(throughput, ThroughputMetric)


def test_datasets_processors_loaders_build_from_cfg() -> None:
    """Spec Sec 3.5: All registered data/hub/loader/processor classes build via build_from_cfg (no network)."""
    synthetic_droid = [
        {
            "observation.images.exterior_1_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.images.exterior_2_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.images.wrist_left": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.state": [0.1, 0.2, 0.3],
        }
    ]
    synthetic_bridge = [
        {
            "observation.images.image_0": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.images.image_1": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.images.image_2": np.zeros((8, 8, 3), dtype=np.uint8),
            "observation.state": [0.4, 0.5, 0.6],
        }
    ]

    ds_3d = build_from_cfg(
        {"type": "BouncingBalls3DDataset", "num_samples": 4, "img_size": 16, "seed": 42},
        DATASETS,
    )
    ds_4d = build_from_cfg(
        {
            "type": "BouncingBalls4DVideoDataset",
            "num_samples": 2,
            "num_frames": 3,
            "img_size": 16,
            "seed": 42,
        },
        DATASETS,
    )
    ds_droid = build_from_cfg(
        {
            "type": "DroidStreamingDataset",
            "num_samples": 1,
            "img_size": 16,
            "sample_iterable": synthetic_droid,
        },
        DATASETS,
    )
    ds_bridge = build_from_cfg(
        {
            "type": "BridgeV2StreamingDataset",
            "num_samples": 1,
            "img_size": 16,
            "sample_iterable": synthetic_bridge,
        },
        DATASETS,
    )
    proc = build_from_cfg({"type": "ImagePreprocessor", "img_size": 16}, PROCESSORS)
    loader_builder = build_from_cfg(
        {"type": "TorchDataLoaderBuilder", "batch_size": 2, "shuffle": False, "num_workers": 0},
        LOADERS,
    )

    assert isinstance(ds_3d, BouncingBalls3DDataset)
    assert isinstance(ds_4d, BouncingBalls4DVideoDataset)
    assert isinstance(ds_droid, DroidStreamingDataset)
    assert isinstance(ds_bridge, BridgeV2StreamingDataset)
    assert isinstance(proc, ImagePreprocessor)
    assert isinstance(loader_builder, TorchDataLoaderBuilder)
    assert len(ds_3d) == 4
    assert len(ds_4d) == 2
    assert ds_4d[0]["videos"].shape == (3, 3, 3, 16, 16)


def test_throughput_metric_hand_worked_and_invalid_inputs() -> None:
    """Spec Sec 9.7: ThroughputMetric computes exact samples_per_second (atol=1e-6), gpu_memory >= 0, rejects <= 0."""
    metric = ThroughputMetric()
    # Exact hand-worked case: 24 samples in 0.5 s => 48.0 samples/sec.
    # atol=1e-6 accounts only for IEEE-754 float division rounding.
    out = metric.compute(num_samples=24, elapsed_seconds=0.5)
    assert math.isclose(out["performance/samples_per_second"], 48.0, abs_tol=1e-6)
    assert out["system/gpu_memory"] >= 0.0

    # Non-power-of-two exact hand-worked case: 15 / 0.25 = 60.0
    out2 = metric.compute(num_samples=15, elapsed_seconds=0.25)
    assert math.isclose(out2["performance/samples_per_second"], 60.0, abs_tol=1e-6)

    with pytest.raises(ValueError):
        metric.compute(num_samples=0, elapsed_seconds=1.0)
    with pytest.raises(ValueError):
        metric.compute(num_samples=-5, elapsed_seconds=1.0)
    with pytest.raises(ValueError):
        metric.compute(num_samples=8, elapsed_seconds=0.0)
    with pytest.raises(ValueError):
        metric.compute(num_samples=8, elapsed_seconds=-0.1)


def test_representation_metric_norm_share_effective_rank_and_mode_selection() -> None:
    """Spec Sec 3.4: norm_share sums to 1.0 (atol=1e-5), rank-1 < 1.5 vs isotropic > 3.0, select_best_mode picks closest."""
    torch.manual_seed(42)
    metric = RepresentationMetric()

    plane_shapes = {"hw": (4, 4), "dh": (4, 4), "wd": (4, 4)}
    lifted_planes = {
        "hw": torch.randn(2, 16, 8),
        "dh": torch.randn(2, 16, 8) * 2.0,
        "wd": torch.randn(2, 16, 8) * 0.5,
    }
    pred_map = {k: torch.randn(2, 16, 8) for k in plane_shapes}
    target_map = {k: torch.randn(2, 16, 8) for k in plane_shapes}

    stats = metric.compute(
        lifted_planes=lifted_planes,
        plane_shapes=plane_shapes,
        pred_map=pred_map,
        target_map=target_map,
    )
    for key in ("diag/norm_share_hw", "diag/norm_share_dh", "diag/norm_share_wd"):
        assert key in stats, f"Missing {key!r}; got keys {sorted(stats.keys())}"
    norm_sum = (
        stats["diag/norm_share_hw"]
        + stats["diag/norm_share_dh"]
        + stats["diag/norm_share_wd"]
    )
    # atol=1e-5 accommodates float32 L2 norm summation across three planes
    assert math.isclose(norm_sum, 1.0, abs_tol=1e-5)

    # Effective rank: rank-1 collapsed matrix vs isotropic random matrix
    collapsed = torch.ones(32, 1) @ torch.randn(1, 16)
    rank_collapsed = RepresentationMetric.effective_rank(collapsed)
    assert 0.99 <= rank_collapsed < 1.5

    isotropic = torch.randn(64, 16)
    rank_isotropic = RepresentationMetric.effective_rank(isotropic)
    assert rank_isotropic > 3.0

    # select_best_mode: (B, M, N, D) -> selects closest candidate mode to target (B, N, D)
    b, m, n, d = 2, 3, 4, 6
    target = torch.ones(b, n, d)
    pred = torch.full((b, m, n, d), -10.0)
    pred[:, 1] = -5.0
    pred[0, 1] = 1.05  # batch 0 closest is mode 1 (both L2 and cosine)
    pred[1, 2] = 0.95  # batch 1 closest is mode 2 (both L2 and cosine)

    best_pred, _ = RepresentationMetric.select_best_mode(pred, target)
    assert best_pred.shape == (b, n, d)
    # atol=1e-6: exact slice selection without lossy transformation
    assert torch.allclose(best_pred[0], pred[0, 1], atol=1e-6)
    assert torch.allclose(best_pred[1], pred[1, 2], atol=1e-6)


def test_image_preprocessor_formats_and_validation() -> None:
    """Spec Sec 3.5: ImagePreprocessor normalizes grayscale, RGBA, uint8 numpy, CHW/HWC tensors; rejects invalid img_size/rank."""
    proc = ImagePreprocessor(img_size=16)

    # Grayscale (H, W) uint8 numpy
    gray_np = np.full((12, 10), 255, dtype=np.uint8)
    out_gray = proc.process(gray_np)
    assert out_gray.shape == (3, 16, 16)
    assert out_gray.dtype == torch.float32
    assert out_gray.min().item() >= 0.0 and out_gray.max().item() <= 1.0
    # atol=1e-5: float32 division by 255.0 + bilinear/nearest resize of constant image
    assert torch.allclose(out_gray, torch.ones(3, 16, 16), atol=1e-5)

    # RGBA (H, W, 4) uint8 numpy
    rgba_np = np.zeros((10, 14, 4), dtype=np.uint8)
    rgba_np[..., 0] = 255  # R=1.0, G=0.0, B=0.0, A=0 (should be dropped)
    out_rgba = proc.process(rgba_np)
    assert out_rgba.shape == (3, 16, 16)
    assert out_rgba.min().item() >= 0.0 and out_rgba.max().item() <= 1.0
    assert torch.allclose(out_rgba[0], torch.ones(16, 16), atol=1e-5)
    assert torch.allclose(out_rgba[1], torch.zeros(16, 16), atol=1e-5)

    # CHW float tensor in [0, 1]
    chw_t = torch.rand(3, 20, 24, generator=torch.Generator().manual_seed(42))
    out_chw = proc.process(chw_t)
    assert out_chw.shape == (3, 16, 16)
    assert out_chw.min().item() >= 0.0 and out_chw.max().item() <= 1.0

    # HWC float tensor in [0, 1]
    hwc_t = torch.rand(20, 24, 3, generator=torch.Generator().manual_seed(43))
    out_hwc = proc.process(hwc_t)
    assert out_hwc.shape == (3, 16, 16)
    assert out_hwc.min().item() >= 0.0 and out_hwc.max().item() <= 1.0

    # Invalid img_size
    with pytest.raises(ValueError):
        ImagePreprocessor(img_size=0)
    with pytest.raises(ValueError):
        ImagePreprocessor(img_size=-8)

    # Wrong rank inputs
    with pytest.raises(ValueError):
        proc.process(torch.zeros(16))
    with pytest.raises(ValueError):
        proc.process(torch.zeros(2, 3, 16, 16))


def test_torch_data_loader_builder_and_validation() -> None:
    """Spec Sec 3.5: TorchDataLoaderBuilder builds working DataLoader over BouncingBalls3DDataset and validates args."""
    ds = BouncingBalls3DDataset(num_samples=4, num_objects=2, img_size=16, seed=42)
    builder = TorchDataLoaderBuilder(batch_size=2, shuffle=False, num_workers=0, drop_last=False)
    loader = builder.build(ds)

    assert isinstance(loader, DataLoader)
    batches = list(loader)
    assert len(batches) == 2
    first = batches[0]
    assert first["images"].shape == (2, 3, 3, 16, 16)
    assert first["coords"].shape == (2, 2, 3)
    assert torch.isfinite(first["images"]).all()

    with pytest.raises(ValueError):
        TorchDataLoaderBuilder(batch_size=0)
    with pytest.raises(ValueError):
        TorchDataLoaderBuilder(batch_size=-2)
    with pytest.raises(ValueError):
        TorchDataLoaderBuilder(num_workers=-1)
