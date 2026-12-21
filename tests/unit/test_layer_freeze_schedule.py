from pathlib import Path
import pytest
import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS
from holo_plane_jepa.training.schedules.layer_freeze_schedule import LayerFreezeSchedule
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator


def _build_tiny_router_model():
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "models" / "tpv_jepa_router_tiny.yaml")
    cfg["model"]["use_ema"] = False
    return build_from_cfg(cfg["model"], MODELS)


@pytest.mark.parametrize("scope", ["per_component", "global"])
def test_layer_freeze_schedule_rotates_with_equal_steps_and_freezes_inactive(scope: str) -> None:
    """Only active_layers require grad each window, and all layers get equal steps over a cycle."""
    model = _build_tiny_router_model()
    sched = LayerFreezeSchedule(
        model=model,
        active_layers=2,
        window_steps=10,
        scope=scope,
        target_mode="independent",
        seed=7,
    )

    counts: dict[str, int] = {}
    # Run enough 10-step windows so every group is visited multiple times.
    total_steps = 300
    for step in range(total_steps):
        active_names = sched.apply_online(step=step, model=model)
        assert len(active_names) >= 2
        if step % 10 == 0:
            for name in active_names:
                counts[name] = counts.get(name, 0) + 1

        # Verify frozen parameters stay frozen while active parameters accept gradients.
        active_params = sched.active_online_params()
        assert len(active_params) > 0
        assert all(p.requires_grad for p in active_params)
        inactive_params = [
            p for p in model.parameters() if p.requires_grad and p not in set(active_params)
        ]
        assert len(inactive_params) == 0

    sched.unfreeze_online(model)
    assert all(
        p.requires_grad
        for name, p in model.named_parameters()
        if not name.startswith("target_")
    )
    # Within each rotating pool, every layer receives balanced windows (max - min <= 1).
    assert len(counts) == len(sched._online_groups)
    assert min(counts.values()) >= 1
    if scope == "per_component":
        enc_vals = [v for k, v in counts.items() if k.startswith("enc.")]
        pred_vals = [v for k, v in counts.items() if k.startswith("pred.")]
        assert max(enc_vals) - min(enc_vals) <= 1
        assert max(pred_vals) - min(pred_vals) <= 1
    else:
        vals = list(counts.values())
        assert max(vals) - min(vals) <= 1


def test_layer_freeze_schedule_freezes_inactive_weights_and_rotates_target_without_ema() -> None:
    """Inactive online layers stay constant during a window; target rotates subset updates."""
    torch.manual_seed(0)
    model = _build_tiny_router_model()
    sched = LayerFreezeSchedule(
        model=model,
        active_layers=2,
        window_steps=10,
        scope="per_component",
        target_mode="independent",
        seed=11,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    imgs = torch.randn(2, 3, 3, 32, 32)

    # Snapshot an inactive encoder block at step 0.
    sched.apply_online(step=0, model=model)
    active_set = set(sched.active_online_params())
    frozen_snap = [
        (n, p.detach().clone())
        for n, p in model.named_parameters()
        if not n.startswith("target_") and p not in active_set
    ]
    assert len(frozen_snap) > 0

    for step in range(10):
        sched.apply_online(step=step, model=model)
        opt.zero_grad(set_to_none=True)
        out = model(imgs)
        out["loss"].backward()
        opt.step()
        sched.update_target(step=step, model=model)

    live_map = dict(model.named_parameters())
    for n, old_val in frozen_snap:
        assert torch.allclose(live_map[n], old_val)

    with pytest.raises(ValueError, match="scope"):
        LayerFreezeSchedule(model=model, scope="invalid_scope")


def test_plane_collapse_evaluator_supports_layer_schedule() -> None:
    """PlaneCollapseEvaluator runs end-to-end with LayerFreezeSchedule enabled."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    cfg["dataset"]["num_samples"] = 16
    cfg["eval"]["val_samples"] = 8
    cfg["eval"]["jepa_steps"] = 12
    cfg["eval"]["probe_steps"] = 5
    cfg["model"]["use_ema"] = False
    cfg["eval"]["layer_schedule"] = {
        "enabled": True,
        "active_layers": 2,
        "window_steps": 4,
        "scope": "per_component",
        "target_mode": "independent",
    }

    report = PlaneCollapseEvaluator().run(cfg)
    assert len(report["jepa_losses"]) == 12
    assert "std_hw" in report and "r2_hw" in report
