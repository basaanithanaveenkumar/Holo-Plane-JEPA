"""Unit, integration, checkpoint-resume, and Section 9.7 CLI/logging tests for
``visualization/``, ``training/``, ``evaluation/``, and ``cli/``.

Generated strictly from ``docs/refactor_map.md``, repo YAML configs, and pkg89 AST stubs.
Uses fixed seeds, small CPU tensors only, and no network access.
"""

from __future__ import annotations

import ast
import copy
import logging
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from loguru import logger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn

import holo_plane_jepa.data
import holo_plane_jepa.losses
import holo_plane_jepa.metrics
import holo_plane_jepa.nn
import holo_plane_jepa.training
import holo_plane_jepa.visualization  # noqa: F401
from holo_plane_jepa.cli.evaluate import main as eval_main
from holo_plane_jepa.cli.evaluate import parse_args as eval_parse_args
from holo_plane_jepa.cli.train import main as train_main
from holo_plane_jepa.cli.train import parse_args as train_parse_args
from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.registries import (
    DATASETS,
    MODELS,
    OPTIMIZERS,
    SCHEDULES,
    VISUALIZERS,
)
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator
from holo_plane_jepa.training.checkpoint_manager import CheckpointManager
from holo_plane_jepa.training.optimizers.adamw_optimizer import AdamWOptimizer
from holo_plane_jepa.training.optimizers.muon_adamw_optimizer import MuonAdamWOptimizer
from holo_plane_jepa.training.schedules.layer_freeze_schedule import LayerFreezeSchedule
from holo_plane_jepa.training.schedules.layer_group_inspector import LayerGroupInspector
from holo_plane_jepa.training.trainer import JepaTrainer
from holo_plane_jepa.visualization.attention_visualizer import AttentionVisualizer
from holo_plane_jepa.visualization.image_canvas import ImageCanvas
from holo_plane_jepa.visualization.pca_visualizer import PcaVisualizer
from holo_plane_jepa.visualization.tpv_affinity_visualizer import TpvAffinityVisualizer
from holo_plane_jepa.visualization.tpv_diagnostics_visualizer import (
    TpvDiagnosticsVisualizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
SRC_ROOT = REPO_ROOT / "src"
SRC_PKG_ROOT = SRC_ROOT / "holo_plane_jepa"


@pytest.fixture(autouse=True)
def _isolate_logging_handlers() -> Any:
    """Restore loguru sinks and stdlib logging root handlers after each test."""
    root_logger = logging.getLogger()
    prev_handlers = list(root_logger.handlers)
    prev_level = root_logger.level
    logger.remove()
    yield
    logger.complete()
    logger.remove()
    root_logger.handlers = prev_handlers
    root_logger.setLevel(prev_level)


class _ToyMixedModule(nn.Module):
    """Minimal mixed-dimension network (2D Linear + 4D Conv2d + 1D Norm) for optimizer tests."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=2)
        self.lin = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).mean(dim=(-2, -1))
        return self.norm(self.lin(h))


def _make_tiny_probe_cfg(log_dir: Path, jepa_steps: int = 2) -> dict[str, Any]:
    """Load `tpv_jepa_collapse_probe.yaml` and shrink counts for fast CPU execution."""
    cfg = ConfigLoader().load(CONFIGS_DIR / "experiments" / "tpv_jepa_collapse_probe.yaml")
    cfg["seed"] = 42
    cfg["device"] = "cpu"
    cfg["dataset"]["num_samples"] = 8
    cfg["eval"]["val_samples"] = 4
    cfg["eval"]["batch_size"] = 4
    cfg["eval"]["jepa_steps"] = jepa_steps
    cfg["eval"]["probe_steps"] = 3
    cfg["eval"]["tensorboard"] = {
        "enabled": True,
        "log_dir": str(log_dir),
        "param_log_every": 1,
        "visual_log_every": 1,
    }
    return cfg


def _resolve_import_targets(file_path: Path) -> list[str]:
    """Extract dotted import targets from AST Import/ImportFrom nodes without importing."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    rel_parts = file_path.relative_to(SRC_ROOT).with_suffix("").parts
    pkg_parts = rel_parts if file_path.name == "__init__.py" else rel_parts[:-1]
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = pkg_parts[:-up] if up > 0 else pkg_parts
                base = ".".join(base_parts)
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module or ""
            if target:
                targets.append(target)
                for alias in node.names:
                    targets.append(f"{target}.{alias.name}")
    return targets


def test_visualizers_registered_and_build_via_cfg() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.6 and `visualization/*.pyi`.

    All four visualizers (`PcaVisualizer`, `AttentionVisualizer`,
    `TpvDiagnosticsVisualizer`, `TpvAffinityVisualizer`) must register in
    `VISUALIZERS`, inherit `BaseVisualizer`, build via `build_from_cfg`, and
    render valid RGB tensors in `[0.0, 1.0]` (`atol=0.0` bounds).
    """
    torch.manual_seed(42)
    expected_classes: dict[str, type[BaseVisualizer]] = {
        "PcaVisualizer": PcaVisualizer,
        "AttentionVisualizer": AttentionVisualizer,
        "TpvDiagnosticsVisualizer": TpvDiagnosticsVisualizer,
        "TpvAffinityVisualizer": TpvAffinityVisualizer,
    }
    built: dict[str, BaseVisualizer] = {}
    for name, cls in expected_classes.items():
        assert name in VISUALIZERS
        obj = build_from_cfg({"type": name, "tile_size": 32}, VISUALIZERS)
        assert isinstance(obj, cls)
        assert isinstance(obj, BaseVisualizer)
        built[name] = obj

    imgs = torch.rand(2, 3, 3, 32, 32)
    shapes = {"hw": (4, 4), "dh": (2, 4), "wd": (4, 2)}
    planes = {
        "hw": torch.randn(2, 16, 12),
        "dh": torch.randn(2, 8, 12),
        "wd": torch.randn(2, 8, 12),
    }
    vit_attn = torch.softmax(torch.randn(6, 4, 16, 16), dim=-1)
    self_attn = torch.softmax(torch.randn(2, 4, 32, 32), dim=-1)

    panels = [
        built["PcaVisualizer"].render(imgs, planes, shapes),
        built["AttentionVisualizer"].render(imgs, vit_attn),
        built["TpvDiagnosticsVisualizer"].render(planes, shapes),
        built["TpvAffinityVisualizer"].render(self_attn, planes, shapes),
    ]
    for panel in panels:
        assert panel.ndim == 3 and panel.shape[0] == 3
        assert float(panel.min()) >= 0.0
        assert float(panel.max()) <= 1.0

    # ImageCanvas PCA & grid packing primitives.
    mean, basis, var_ratio, eff_rank = ImageCanvas.fit_pca_basis(torch.randn(16, 12))
    assert mean.shape[-1] == 12
    assert basis.shape == (12, 3)
    assert var_ratio.shape == (3,)
    assert eff_rank >= 1.0
    rgb_tokens, min_v, max_v = ImageCanvas.project_to_rgb(torch.randn(16, 12), mean, basis)
    assert rgb_tokens.shape == (16, 3)
    assert min_v.shape[-1] == 3 and max_v.shape[-1] == 3
    assert float(rgb_tokens.min()) >= 0.0 and float(rgb_tokens.max()) <= 1.0

    # Attention capture toggle on TriPlaneJepaModel.
    model_cfg = ConfigLoader().load(CONFIGS_DIR / "models" / "tpv_jepa_tiny.yaml")
    model = build_from_cfg(model_cfg["model"], MODELS)
    AttentionVisualizer.set_attention_capture(model, True)
    AttentionVisualizer.set_attention_capture(model, False)


def test_optimizers_and_schedules_registered_and_build_via_cfg() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.6 and `training/{optimizers,schedules}/*.pyi`.

    Verifies `MuonAdamWOptimizer` (`muon` & `MuonAdamWOptimizer`), `AdamWOptimizer`
    (`adamw` & `AdamWOptimizer`), and `LayerFreezeSchedule` build cleanly via
    `build_from_cfg` with forwarded kwargs and execute parameter updates / freezing.
    """
    torch.manual_seed(42)

    for key, expected_cls in (
        ("muon", MuonAdamWOptimizer),
        ("MuonAdamWOptimizer", MuonAdamWOptimizer),
        ("adamw", AdamWOptimizer),
        ("AdamWOptimizer", AdamWOptimizer),
    ):
        assert key in OPTIMIZERS
        net = _ToyMixedModule()
        opt = build_from_cfg(
            {"type": key, "lr": 1e-3, "weight_decay": 0.01},
            OPTIMIZERS,
            params=net.parameters(),
        )
        assert isinstance(opt, expected_cls)

        x = torch.randn(2, 3, 4, 4)
        opt.zero_grad(set_to_none=True)
        loss = net(x).pow(2).mean()
        loss.backward()
        before = net.lin.weight.detach().clone()
        opt.step()
        assert not torch.allclose(net.lin.weight, before, atol=0.0, rtol=0.0)

        if isinstance(opt, MuonAdamWOptimizer):
            saved = opt.state_dict()
            opt2 = MuonAdamWOptimizer(net.parameters(), lr=1e-3, weight_decay=0.01)
            opt2.load_state_dict(saved)
            assert set(opt2.state_dict().keys()) == set(saved.keys())

    assert "LayerFreezeSchedule" in SCHEDULES
    model_cfg = ConfigLoader().load(CONFIGS_DIR / "models" / "tpv_jepa_router_tiny.yaml")
    model_cfg["model"]["use_ema"] = False
    model = build_from_cfg(model_cfg["model"], MODELS)

    enc_groups, pred_groups, target_pairs = LayerGroupInspector.extract_all(model)
    assert len(enc_groups) > 0
    assert len(pred_groups) > 0
    assert len(target_pairs) > 0

    sched = build_from_cfg(
        {
            "type": "LayerFreezeSchedule",
            "active_layers": 2,
            "window_steps": 4,
            "scope": "global",
            "target_mode": "matched",
            "seed": 42,
        },
        SCHEDULES,
        model=model,
    )
    assert isinstance(sched, LayerFreezeSchedule)
    active_names = sched.apply_online(step=0, model=model)
    assert len(active_names) >= 2
    assert all(p.requires_grad for p in sched.active_online_params())
    sched.update_target(step=0, model=model)
    sched.unfreeze_online(model)
    assert all(
        p.requires_grad
        for name, p in model.named_parameters()
        if not name.startswith("target_")
    )

    with pytest.raises(ValueError):
        MuonAdamWOptimizer(_ToyMixedModule().parameters(), lr=0.0)
    with pytest.raises(ValueError):
        MuonAdamWOptimizer(_ToyMixedModule().parameters(), lr=1e-3, weight_decay=-0.1)
    with pytest.raises(ValueError):
        LayerFreezeSchedule(model=model, scope="bad_scope")
    with pytest.raises(ValueError):
        LayerFreezeSchedule(model=model, target_mode="bad_target_mode")


def test_checkpoint_manager_save_load_resume_and_missing_path(tmp_path: Path) -> None:
    """Checks `training/checkpoint_manager.pyi` and `docs/refactor_map.md` Sec. 3.6.

    Verifies `save` creates `last.pt` + `resolved_config.yaml`, `load_weights(..., strict=True)`
    restores identical weights (`atol=0.0, rtol=0.0`), missing paths raise
    `FileNotFoundError`, and `resume` restores weights, optimizer state, RNG state,
    and saved step count.
    """
    torch.manual_seed(123)
    model = _ToyMixedModule()
    opt = AdamWOptimizer(model.parameters(), lr=1e-3, weight_decay=0.01)

    # Run 1 optimization step so optimizer buffers (exp_avg, exp_avg_sq, step) exist.
    x = torch.randn(2, 3, 4, 4)
    opt.zero_grad(set_to_none=True)
    model(x).pow(2).mean().backward()
    opt.step()

    cfg = {"seed": 123, "device": "cpu", "eval": {"jepa_steps": 5}}
    ckpt_dir = tmp_path / "checkpoints"
    manager = CheckpointManager(ckpt_dir)
    ckpt_path = manager.save(model=model, step=5, cfg=cfg, optimizer=opt)

    assert ckpt_path == ckpt_dir / "last.pt"
    assert ckpt_path.exists()
    resolved_yaml = ckpt_dir / "resolved_config.yaml"
    assert resolved_yaml.exists()
    assert yaml.safe_load(resolved_yaml.read_text(encoding="utf-8")) == cfg

    # Capture next RNG draw right after saving so resume RNG parity is exact (atol=0.0).
    expected_rng_draw = torch.rand(6)

    # load_weights restores exact parameters (atol=0.0, rtol=0.0 — serialized bit-exact copy).
    torch.manual_seed(999)
    model_loaded = _ToyMixedModule()
    CheckpointManager.load_weights(model_loaded, ckpt_path, strict=True)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(model_loaded.state_dict()[k], v, atol=0.0, rtol=0.0)

    # Missing paths must raise FileNotFoundError.
    missing_path = tmp_path / "nonexistent.pt"
    with pytest.raises(FileNotFoundError):
        CheckpointManager.load_weights(model_loaded, missing_path, strict=True)
    with pytest.raises(FileNotFoundError):
        CheckpointManager.resume(model_loaded, opt, missing_path)

    # Perturb model, optimizer, and RNG state, then resume.
    torch.manual_seed(7777)
    _ = torch.rand(12)
    model_resumed = _ToyMixedModule()
    with torch.no_grad():
        for p in model_resumed.parameters():
            p.zero_()
    opt_resumed = AdamWOptimizer(model_resumed.parameters(), lr=1e-3, weight_decay=0.01)

    restored_step = CheckpointManager.resume(model_resumed, opt_resumed, ckpt_path)
    assert restored_step == 5

    for k, v in model.state_dict().items():
        torch.testing.assert_close(model_resumed.state_dict()[k], v, atol=0.0, rtol=0.0)

    saved_opt_state = opt.state_dict()["state"]
    resumed_opt_state = opt_resumed.state_dict()["state"]
    assert set(resumed_opt_state.keys()) == set(saved_opt_state.keys())
    for param_id, state_vals in saved_opt_state.items():
        for buf_name, buf_val in state_vals.items():
            if isinstance(buf_val, torch.Tensor):
                torch.testing.assert_close(
                    resumed_opt_state[param_id][buf_name],
                    buf_val,
                    atol=0.0,
                    rtol=0.0,
                )
            else:
                assert resumed_opt_state[param_id][buf_name] == buf_val

    resumed_rng_draw = torch.rand(6)
    torch.testing.assert_close(resumed_rng_draw, expected_rng_draw, atol=0.0, rtol=0.0)


def test_jepa_trainer_and_evaluator_short_run_tensorboard_and_resume(tmp_path: Path) -> None:
    """Checks `JepaTrainer`, `PlaneCollapseEvaluator`, checkpointing, resume, and Sec. 9.7 TB tags.

    Runs 2 JEPA steps with TensorBoard enabled, verifies `last.pt`,
    `resolved_config.yaml`, and Section 9.7 tags (`train/loss/total`,
    `optim/learning_rate`, `optim/grad_norm`, `performance/samples_per_second`,
    `system/gpu_memory`, `eval/metric/r2_all_3d`), then resumes for 2 more steps
    (`jepa_steps=4`) and verifies steps 3..4 execute cleanly.
    """
    log_dir = tmp_path / "tb_run"
    cfg = _make_tiny_probe_cfg(log_dir=log_dir, jepa_steps=2)

    report_1 = PlaneCollapseEvaluator().run(copy.deepcopy(cfg))
    assert len(report_1["jepa_losses"]) == 2
    assert "r2_all_3d" in report_1

    ckpt_path = log_dir / "last.pt"
    resolved_cfg_path = log_dir / "resolved_config.yaml"
    assert ckpt_path.exists()
    assert resolved_cfg_path.exists()

    event_files = list(log_dir.glob("events.out.tfevents.*"))
    assert len(event_files) >= 1

    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))
    required_tags = {
        "train/loss/total",
        "optim/learning_rate",
        "optim/grad_norm",
        "performance/samples_per_second",
        "system/gpu_memory",
        "eval/metric/r2_all_3d",
    }
    missing_tags = required_tags - scalar_tags
    assert not missing_tags, f"Missing Section 9.7 TensorBoard tags: {missing_tags}"
    assert len(ea.Scalars("train/loss/total")) == 2

    # Resume from last.pt for steps 3..4 cleanly.
    cfg_resume = copy.deepcopy(cfg)
    cfg_resume["eval"]["jepa_steps"] = 4
    report_2 = PlaneCollapseEvaluator().run(cfg_resume, resume_path=ckpt_path)
    assert len(report_2["jepa_losses"]) == 2

    saved_ckpt = torch.load(ckpt_path, weights_only=False)
    assert saved_ckpt["step"] == 4

    # Also verify JepaTrainer direct lifecycle (train + close).
    direct_dir = tmp_path / "direct_trainer"
    direct_cfg = _make_tiny_probe_cfg(log_dir=direct_dir, jepa_steps=2)
    train_ds = build_from_cfg(direct_cfg["dataset"], DATASETS)
    model = build_from_cfg(direct_cfg["model"], MODELS)
    trainer = JepaTrainer(cfg=direct_cfg, model=model, train_ds=train_ds)
    losses, out_ckpt = trainer.train()
    trainer.close()
    assert len(losses) == 2
    assert out_ckpt is not None and out_ckpt.exists()


def test_cli_train_and_evaluate_parse_args_and_eval_e2e(tmp_path: Path) -> None:
    """Checks `cli/train.pyi` & `cli/evaluate.pyi` `parse_args` and end-to-end eval CLI.

    Verifies `--config`, `--steps`, `--log-dir`, `--resume` on `cli.train.parse_args`,
    `--config`, `--checkpoint` on `cli.evaluate.parse_args`, and executes
    `cli.evaluate.main` end-to-end from a saved checkpoint under `tmp_path`.
    """
    train_args = train_parse_args(
        [
            "--config",
            "configs/smoke/tpv_jepa_smoke.yaml",
            "--steps",
            "4",
            "--log-dir",
            str(tmp_path / "train_logs"),
            "--resume",
            str(tmp_path / "last.pt"),
        ]
    )
    assert str(train_args.config) == "configs/smoke/tpv_jepa_smoke.yaml"
    assert train_args.steps == 4
    assert str(train_args.log_dir) == str(tmp_path / "train_logs")
    assert str(train_args.resume) == str(tmp_path / "last.pt")

    cfg = _make_tiny_probe_cfg(log_dir=tmp_path / "eval_logs", jepa_steps=1)
    cfg["eval"]["tensorboard"]["enabled"] = False
    cfg_path = tmp_path / "tiny_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    torch.manual_seed(42)
    model = build_from_cfg(cfg["model"], MODELS)
    ckpt_path = CheckpointManager(tmp_path / "eval_ckpt").save(
        model=model,
        step=1,
        cfg=cfg,
    )

    eval_args = eval_parse_args(
        ["--config", str(cfg_path), "--checkpoint", str(ckpt_path)]
    )
    assert str(eval_args.config) == str(cfg_path)
    assert str(eval_args.checkpoint) == str(ckpt_path)

    eval_main(["--config", str(cfg_path), "--checkpoint", str(ckpt_path)])
    logger.complete()

    # Also verify cli/train.py end-to-end execution + --resume via CLI.
    cli_log_dir = tmp_path / "cli_train_logs"
    train_main(
        [
            "--config",
            str(cfg_path),
            "--steps",
            "2",
            "--log-dir",
            str(cli_log_dir),
        ]
    )
    logger.complete()
    assert (cli_log_dir / "last.pt").exists()
    assert (cli_log_dir / "resolved_config.yaml").exists()
    assert (cli_log_dir / "train.log").exists()

    train_main(
        [
            "--config",
            str(cfg_path),
            "--steps",
            "4",
            "--log-dir",
            str(cli_log_dir),
            "--resume",
            str(cli_log_dir / "last.pt"),
        ]
    )
    logger.complete()
    assert torch.load(cli_log_dir / "last.pt", weights_only=False)["step"] == 4


def test_repo_hygiene_no_banned_files_old_dirs_or_layer_violations() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.1-3.6 repo structure and import boundaries.

    Verifies no `utils.py`, `common.py`, or `misc.py` exists anywhere under
    `src/holo_plane_jepa/`, no legacy `registries/`, `config/`, `models/`, or
    `datasets/` top-level directories remain, and strict package import boundaries hold.
    """
    banned_names = {"utils.py", "common.py", "misc.py"}
    found_banned = [
        p.relative_to(SRC_PKG_ROOT)
        for p in SRC_PKG_ROOT.rglob("*.py")
        if p.name in banned_names
    ]
    assert not found_banned, f"Banned generic modules found: {found_banned}"

    legacy_top_dirs = ("registries", "config", "models", "datasets")
    remaining_legacy = [d for d in legacy_top_dirs if (SRC_PKG_ROOT / d).exists()]
    assert not remaining_legacy, f"Legacy top-level dirs still exist: {remaining_legacy}"

    assert not (SRC_PKG_ROOT / "visualization" / "representation_visualizer.py").exists()

    boundary_rules: list[tuple[str, tuple[str, ...]]] = [
        (
            "visualization",
            (
                "holo_plane_jepa.training",
                "holo_plane_jepa.evaluation",
                "holo_plane_jepa.cli",
            ),
        ),
        (
            "training",
            (
                "holo_plane_jepa.evaluation",
                "holo_plane_jepa.cli",
            ),
        ),
        (
            "evaluation",
            ("holo_plane_jepa.cli",),
        ),
    ]
    for subpkg, forbidden_prefixes in boundary_rules:
        subpkg_dir = SRC_PKG_ROOT / subpkg
        assert subpkg_dir.is_dir(), f"Missing expected package: {subpkg_dir}"
        for py_file in sorted(subpkg_dir.rglob("*.py")):
            targets = _resolve_import_targets(py_file)
            for target in targets:
                for bad_prefix in forbidden_prefixes:
                    assert not (
                        target == bad_prefix or target.startswith(f"{bad_prefix}.")
                    ), f"{py_file} violates import boundary by importing {target}"
