from pathlib import Path
import pytest
import torch
import torch.nn as nn

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.training.optimizers.muon_adamw_optimizer import MuonAdamWOptimizer
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator
from holo_plane_jepa.logging_utils.tensorboard_logger import TensorBoardExperimentLogger


class _TinyMixedNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=2)  # 4D weight + 1D bias
        self.lin = nn.Linear(4, 4)  # 2D weight + 1D bias
        self.norm = nn.LayerNorm(4)  # 1D weight + 1D bias
        self.query = nn.Parameter(torch.randn(1, 2, 4))  # 3D param

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).mean(dim=(-2, -1))
        return self.norm(self.lin(h)) + self.query.mean(dim=1)


def test_muon_adamw_optimizer_splits_2d_and_non_2d_and_handles_frozen() -> None:
    """MuonAdamWOptimizer routes 2D matrices to Muon and other params to AdamW cleanly."""
    model = _TinyMixedNet()
    opt = MuonAdamWOptimizer(model.parameters(), lr=1e-3, weight_decay=0.01)

    assert len(opt.muon_params) == 1  # lin.weight (2D)
    assert len(opt.adamw_params) == 6  # conv.weight (4D), biases, norm, query

    # Freeze lin.weight mid-run (simulating LayerFreezeSchedule) and ensure step() still works.
    x = torch.randn(2, 3, 4, 4)
    model.lin.weight.requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    loss = model(x).pow(2).mean()
    loss.backward()
    lin_before = model.lin.weight.detach().clone()
    conv_before = model.conv.weight.detach().clone()
    opt.step()

    assert torch.allclose(model.lin.weight, lin_before)
    assert not torch.allclose(model.conv.weight, conv_before)

    with pytest.raises(ValueError, match="positive"):
        MuonAdamWOptimizer(model.parameters(), lr=0.0)


def test_tensorboard_logger_writes_events_for_all_named_parameters(tmp_path: Path) -> None:
    """TensorBoardExperimentLogger logs scalars and histograms for every named parameter."""
    model = _TinyMixedNet()
    loss = model(torch.randn(2, 3, 4, 4)).pow(2).mean()
    loss.backward()

    log_dir = tmp_path / "tb_run"
    tb = TensorBoardExperimentLogger(log_dir=log_dir)
    tb.log_scalars(step=1, metrics={"loss/total": float(loss.item()), "eval/std_hw": 0.025})
    logged_names = tb.log_all_parameters(step=1, model=model, include_histograms=True)
    tb.close()

    expected_names = {n for n, _ in model.named_parameters()}
    assert set(logged_names) == expected_names
    event_files = list(log_dir.glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    assert event_files[0].stat().st_size > 0


def test_base_config_defaults_to_muon_and_evaluator_runs(tmp_path: Path) -> None:
    """configs/base.yaml defaults eval.optimizer to 'muon' and PlaneCollapseEvaluator executes it."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_layer_freeze_no_tricks.yaml")
    assert cfg["eval"]["optimizer"] == "muon"

    cfg["dataset"]["num_samples"] = 16
    cfg["eval"]["val_samples"] = 8
    cfg["eval"]["jepa_steps"] = 4
    cfg["eval"]["probe_steps"] = 5
    cfg["eval"]["tensorboard"] = {
        "enabled": True,
        "log_dir": str(tmp_path / "tb_eval"),
        "param_log_every": 2,
    }

    report = PlaneCollapseEvaluator().run(cfg)
    assert len(report["jepa_losses"]) == 4
    assert len(list((tmp_path / "tb_eval").glob("events.out.tfevents.*"))) == 1
