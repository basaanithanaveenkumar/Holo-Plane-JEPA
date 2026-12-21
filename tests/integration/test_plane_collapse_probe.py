from pathlib import Path

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator


def test_plane_collapse_evaluator_runs_end_to_end() -> None:
    """PlaneCollapseEvaluator trains JEPA and runs 3 independent plane coordinate probes."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_collapse_probe.yaml")

    # Override tiny counts so unit/integration test completes rapidly on CPU.
    cfg["dataset"]["num_samples"] = 16
    cfg["eval"]["val_samples"] = 8
    cfg["eval"]["jepa_steps"] = 3
    cfg["eval"]["probe_steps"] = 5

    report = PlaneCollapseEvaluator().run(cfg)

    for key in (
        "std_hw",
        "std_dh",
        "std_wd",
        "mse_hw",
        "mse_dh",
        "mse_wd",
        "r2_hw",
        "r2_dh",
        "r2_wd",
        "vertical_collapse_detected",
        "representation_collapse_detected",
        "jepa_losses",
    ):
        assert key in report

    assert len(report["jepa_losses"]) == 3
    assert report["mse_hw"] >= 0.0
    assert report["mse_dh"] >= 0.0
    assert report["mse_wd"] >= 0.0
    assert isinstance(report["vertical_collapse_detected"], bool)
    assert isinstance(report["representation_collapse_detected"], bool)
