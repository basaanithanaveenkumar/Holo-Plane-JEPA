"""Unit and Section 9.7 logging tests for Package 1 (`core/` and `logging_utils/`).

Written strictly from `docs/refactor_map.md`, `configs/logging/default.yaml`, and
Package 1 AST stubs. Uses fixed seeds, CPU tensors only, and no network access.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from loguru import logger
from pydantic import ValidationError
from torch import nn

from holo_plane_jepa.core import (
    BLOCKS,
    DATASETS,
    GENERATORS,
    LAYERS,
    LOADERS,
    LOSSES,
    METRICS,
    MODELS,
    OPTIMIZERS,
    PROCESSORS,
    SCHEDULES,
    VISUALIZERS,
    ConfigLoader,
    ExperimentConfig,
    LoggingConfig,
    Registry,
    build_from_cfg,
)
from holo_plane_jepa.core import registries as registries_mod
from holo_plane_jepa.logging_utils import (
    LoguruConfigurator,
    TensorBoardExperimentLogger,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


@pytest.fixture(autouse=True)
def _reset_loguru_and_stdlib_logging() -> Any:
    """Isolate loguru sinks and stdlib root handlers across tests."""
    root_logger = logging.getLogger()
    prev_handlers = list(root_logger.handlers)
    prev_level = root_logger.level
    logger.remove()
    yield
    logger.complete()
    logger.remove()
    root_logger.handlers = prev_handlers
    root_logger.setLevel(prev_level)


def test_all_twelve_canonical_registries_exist() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.1 and `core/registries.pyi`.

    All 12 canonical registries must exist in `holo_plane_jepa.core.registries`,
    be re-exported from `holo_plane_jepa.core`, and be distinct `Registry` instances.
    """
    expected_names = [
        "LAYERS",
        "BLOCKS",
        "MODELS",
        "LOSSES",
        "METRICS",
        "DATASETS",
        "LOADERS",
        "PROCESSORS",
        "GENERATORS",
        "VISUALIZERS",
        "OPTIMIZERS",
        "SCHEDULES",
    ]
    core_exports = [
        LAYERS,
        BLOCKS,
        MODELS,
        LOSSES,
        METRICS,
        DATASETS,
        LOADERS,
        PROCESSORS,
        GENERATORS,
        VISUALIZERS,
        OPTIMIZERS,
        SCHEDULES,
    ]
    seen_ids: set[int] = set()
    for attr_name, exported in zip(expected_names, core_exports, strict=True):
        reg = getattr(registries_mod, attr_name)
        assert isinstance(reg, Registry)
        assert reg is exported
        assert id(reg) not in seen_ids
        seen_ids.add(id(reg))


def test_registry_register_alias_keys_and_unknown_lookup() -> None:
    """Checks `core/registry.pyi`: register/register_module, keys, contains, KeyError.

    Unknown lookups must raise `KeyError` whose message lists valid registered names.
    """
    reg = Registry("unit_layers")

    @reg.register()
    class AlphaLayer:
        pass

    @reg.register("BetaAlias")
    class BetaLayer:
        pass

    @reg.register_module("GammaLegacy")
    class GammaLayer:
        pass

    assert reg.get("AlphaLayer") is AlphaLayer
    assert reg.get("BetaAlias") is BetaLayer
    assert reg.get("GammaLegacy") is GammaLayer
    assert "AlphaLayer" in reg
    assert "MissingLayer" not in reg
    assert reg.keys() == ["AlphaLayer", "BetaAlias", "GammaLegacy"]
    assert "unit_layers" in repr(reg)

    with pytest.raises(KeyError) as exc_info:
        reg.get("MissingLayer")
    msg = str(exc_info.value)
    assert "AlphaLayer" in msg
    assert "BetaAlias" in msg
    assert "GammaLegacy" in msg


def test_registry_rejects_duplicates_unless_forced() -> None:
    """Checks `core/registry.pyi`: duplicate names raise unless `force=True`."""
    reg = Registry("unit_dup")

    @reg.register("SameName")
    class FirstImpl:
        pass

    with pytest.raises((KeyError, ValueError)):

        @reg.register("SameName")
        class SecondImpl:
            pass

    @reg.register("SameName", force=True)
    class ForcedImpl:
        pass

    assert reg.get("SameName") is ForcedImpl


def test_build_from_cfg_handles_extra_kwargs_and_invalid_inputs() -> None:
    """Checks `core/builder.pyi`: extra kwargs forwarding and invalid input errors.

    Uses exact literal equality (`abs_tol=0.0`) on numeric hyperparameters.
    """
    reg = Registry("unit_opt")

    @reg.register()
    class DummyComponent:
        def __init__(self, lr: float, params: list[int], weight_decay: float = 0.0) -> None:
            self.lr = lr
            self.params = params
            self.weight_decay = weight_decay

    built = build_from_cfg(
        {"type": "DummyComponent", "lr": 1e-3, "weight_decay": 1e-2},
        reg,
        params=[1, 2, 3],
    )
    assert isinstance(built, DummyComponent)
    assert built.lr == 1e-3
    assert built.weight_decay == 1e-2
    assert built.params == [1, 2, 3]

    with pytest.raises((TypeError, ValueError)):
        build_from_cfg("not_a_dict", reg)  # type: ignore[arg-type]

    with pytest.raises((KeyError, ValueError)):
        build_from_cfg({"lr": 1e-3}, reg)

    with pytest.raises(KeyError):
        build_from_cfg({"type": "UnknownComponent"}, reg)

    with pytest.raises(TypeError):
        build_from_cfg({"type": "DummyComponent", "lr": 1e-3, "bad_kwarg": 99}, reg, params=[1])


def test_config_loader_validates_all_repo_configs_against_experiment_config() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 4 and `core/config_loader.pyi`.

    All non-logging YAML files under `configs/` must load cleanly and validate
    against `ExperimentConfig` (`StrictModel`).
    """
    loader = ConfigLoader()
    yaml_paths = [
        p for p in sorted(CONFIGS_DIR.rglob("*.yaml")) if "logging" not in p.relative_to(CONFIGS_DIR).parts
    ]
    assert len(yaml_paths) > 0

    for cfg_path in yaml_paths:
        resolved = loader.load(cfg_path, validate=True)
        assert isinstance(resolved, dict)
        validated = ExperimentConfig.model_validate(resolved)
        assert isinstance(validated, ExperimentConfig)


def test_config_loader_base_inheritance_and_rejects_unknown_top_level_key(tmp_path: Path) -> None:
    """Checks `core/config_loader.pyi` & `core/schemas/experiment_config.pyi`.

    Verifies `_base_` inheritance merges cleanly and misspelled/unknown top-level keys
    raise Pydantic `ValidationError` when `validate=True`.
    """
    base_path = tmp_path / "base.yaml"
    base_path.write_text(
        "seed: 7\ndevice: cpu\nmodel:\n  type: ToyModel\n  dim: 16\n",
        encoding="utf-8",
    )
    child_path = tmp_path / "child.yaml"
    child_path.write_text(
        "_base_: base.yaml\nmodel:\n  dim: 32\n",
        encoding="utf-8",
    )

    loader = ConfigLoader()
    merged = loader.load(child_path, validate=True)
    assert merged["seed"] == 7
    assert merged["device"] == "cpu"
    assert merged["model"] == {"type": "ToyModel", "dim": 32}

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("seed: 7\nmodle:\n  type: ToyModel\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        loader.load(bad_path, validate=True)

    raw_bad = loader.load(bad_path, validate=False)
    assert "modle" in raw_bad


def test_config_loader_load_logging_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks `configs/logging/default.yaml`, `core/config_loader.pyi`, `core/schemas/logging_config.pyi`.

    Verifies default logging config loads as `LoggingConfig` with `enqueue=True` and `diagnose=False`.
    """
    monkeypatch.chdir(REPO_ROOT)
    cfg = ConfigLoader().load_logging_config("configs/logging/default.yaml")
    assert isinstance(cfg, LoggingConfig)
    assert cfg.console_level == "INFO"
    assert cfg.file_level == "DEBUG"
    assert cfg.rotation == "50 MB"
    assert cfg.enqueue is True
    assert cfg.diagnose is False
    assert cfg.scalar_log_every == 1
    assert cfg.visual_log_every == 50
    assert cfg.param_log_every == 500


def test_loguru_configurator_rank0_and_stdlib_interception(tmp_path: Path) -> None:
    """Checks Section 9.7 `LoguruConfigurator` rank-0 file sink and stdlib interception.

    Calls `logger.complete()` before reading `train.log` because `enqueue=True` writes
    asynchronously.
    """
    log_cfg = ConfigLoader().load_logging_config(CONFIGS_DIR / "logging" / "default.yaml")
    log_file = LoguruConfigurator.configure(
        log_dir=tmp_path,
        config=log_cfg,
        rank=0,
        run_name="smoke_r0",
        stage="train",
    )

    logger.debug("rank0 debug message")
    logger.info("rank0 info message")
    logging.warning("stdlib warning intercepted")  # noqa: LOG015
    logging.getLogger("third_party.stdlib_check").warning("named stdlib warning intercepted")
    logger.complete()

    expected_log = tmp_path / "train.log"
    assert log_file == expected_log
    assert expected_log.exists()
    content = expected_log.read_text(encoding="utf-8")
    assert "rank0 debug message" in content
    assert "rank0 info message" in content
    assert "stdlib warning intercepted" in content
    assert "named stdlib warning intercepted" in content
    assert "run=smoke_r0" in content
    assert "stage=train" in content
    assert "rank=0" in content


def test_loguru_configurator_rank1_warnings_and_errors_only(tmp_path: Path) -> None:
    """Checks Section 9.7 `LoguruConfigurator` rank-1 behavior (`train_rank1.log`).

    Rank 1 must write warnings/errors to `train_rank1.log` and suppress info/debug.
    """
    log_cfg = ConfigLoader().load_logging_config(CONFIGS_DIR / "logging" / "default.yaml")
    log_file = LoguruConfigurator.configure(
        log_dir=tmp_path,
        config=log_cfg,
        rank=1,
        run_name="smoke_r1",
        stage="train",
    )

    logger.info("rank1 info suppressed")
    logger.warning("rank1 warning visible")
    logger.error("rank1 error visible")
    logger.complete()

    expected_log = tmp_path / "train_rank1.log"
    assert log_file == expected_log
    assert expected_log.exists()
    assert not (tmp_path / "train.log").exists()
    content = expected_log.read_text(encoding="utf-8")
    assert "rank1 info suppressed" not in content
    assert "rank1 warning visible" in content
    assert "rank1 error visible" in content


def test_loguru_configurator_metadata_and_exception_once(tmp_path: Path) -> None:
    """Checks `logging_utils/loguru_configurator.pyi`: `log_run_metadata` & `log_exception_once`."""
    LoguruConfigurator.configure(
        log_dir=tmp_path,
        config=LoggingConfig(),
        rank=0,
        run_name="meta_test",
        stage="train",
    )
    LoguruConfigurator.log_run_metadata(
        cfg={"seed": 42, "device": "cpu"},
        config_path="configs/smoke/tpv_jepa_smoke.yaml",
        seed=42,
        device="cpu",
        param_counts={"total": 2048},
        dataset_sizes={"train": 32},
    )
    try:
        raise RuntimeError("sentinel_unhandled_failure")
    except RuntimeError as exc:
        LoguruConfigurator.log_exception_once(exc)
    logger.complete()

    content = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert "42" in content
    assert "cpu" in content
    assert "2048" in content
    assert "32" in content
    assert "sentinel_unhandled_failure" in content
    assert "RuntimeError: sentinel_unhandled_failure" in content
    assert content.count("| ERROR") == 1


def test_tensorboard_logger_rank0_writes_events_and_rank1_is_noop(tmp_path: Path) -> None:
    """Checks Section 9.7 `TensorBoardExperimentLogger` rank-0 writing & rank-1 no-op.

    Uses fixed seed (`torch.manual_seed(42)`) and tiny CPU tensors; no network.
    """
    torch.manual_seed(42)
    r0_dir = tmp_path / "tb_rank0"
    r1_dir = tmp_path / "tb_rank1"

    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    loss = model(x).sum()
    loss.backward()

    tb_r0 = TensorBoardExperimentLogger(log_dir=r0_dir, rank=0)
    tb_r0.log_scalars(step=0, metrics={"loss/total": float(loss.item())})
    tb_r0.log_text("meta/summary", "unit test run", step=0)
    tb_r0.log_config({"seed": 42, "device": "cpu"}, step=0)
    tb_r0.log_image("vis/sample", torch.rand(3, 8, 8), step=0)
    tb_r0.log_embeddings("emb/proj", torch.randn(6, 4), metadata=[f"s{i}" for i in range(6)], step=0)
    logged_params = tb_r0.log_all_parameters(step=0, model=model, include_histograms=True)
    tb_r0.log_hparams({"lr": 1e-3}, {"hparam/loss": 0.25})
    tb_r0.flush()
    tb_r0.close()

    assert len(logged_params) > 0
    assert any("tfevents" in p.name for p in r0_dir.rglob("*"))

    tb_r1 = TensorBoardExperimentLogger(log_dir=r1_dir, rank=1)
    tb_r1.log_scalars(step=0, metrics={"loss/total": 1.0})
    tb_r1.log_text("meta/summary", "noop", step=0)
    tb_r1.log_config({"seed": 42}, step=0)
    tb_r1.log_image("vis/sample", torch.rand(3, 8, 8), step=0)
    tb_r1.log_embeddings("emb/proj", torch.randn(6, 4), metadata=[f"s{i}" for i in range(6)], step=0)
    assert tb_r1.log_all_parameters(step=0, model=model, include_histograms=True) == []
    tb_r1.log_hparams({"lr": 1e-3}, {"hparam/loss": 0.25})
    tb_r1.flush()
    tb_r1.close()

    assert not r1_dir.exists()


def test_tensorboard_logger_purge_step_and_context_manager_on_exception(tmp_path: Path) -> None:
    """Checks Section 9.7 `TensorBoardExperimentLogger` `purge_step` resume & context manager."""
    tb_dir = tmp_path / "tb_resume"

    with TensorBoardExperimentLogger(log_dir=tb_dir, rank=0) as tb:
        for step in range(4):
            tb.log_scalars(step=step, metrics={"loss/total": float(4 - step)})

    with (
        pytest.raises(ValueError, match="simulated_crash"),
        TensorBoardExperimentLogger(log_dir=tb_dir, rank=0, purge_step=2) as tb_resumed,
    ):
        tb_resumed.log_scalars(step=2, metrics={"loss/total": 1.5})
        raise ValueError("simulated_crash")

    event_files = [p for p in tb_dir.rglob("*") if "tfevents" in p.name]
    assert len(event_files) >= 2
