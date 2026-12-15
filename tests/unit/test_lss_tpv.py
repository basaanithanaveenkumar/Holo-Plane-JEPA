from pathlib import Path
import pytest
import torch

from holo_plane_jepa.config.config_loader import ConfigLoader
from holo_plane_jepa.nn.lss_tpv_lifter import LssTpvViewLifter
from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import MODELS, VIEW_LIFTERS
from holo_plane_jepa.training.plane_collapse_evaluator import PlaneCollapseEvaluator


def test_lss_tpv_view_lifter_outputs_orthogonal_planes_and_depth_distributions() -> None:
    """LssTpvViewLifter splats frustum features and normalized orthogonal-axis depth distributions."""
    lifter = build_from_cfg(
        {
            "type": "LssTpvViewLifter",
            "num_cams": 3,
            "tpv_h": 4,
            "tpv_w": 6,
            "tpv_z": 2,
            "embed_dim": 96,
            "num_depth_bins": 12,
            "num_axis_bins": 6,
        },
        VIEW_LIFTERS,
    )
    cam_tokens = torch.randn(2, 3, 16, 96, requires_grad=True)
    out = lifter(cam_tokens)

    assert out["hw"].shape == (2, 24, 96)
    assert out["dh"].shape == (2, 8, 96)
    assert out["wd"].shape == (2, 12, 96)
    assert out["depth_hw"].shape == (2, 24, 6)
    assert out["depth_dh"].shape == (2, 8, 6)
    assert out["depth_wd"].shape == (2, 12, 6)
    assert out["cam_depth_probs"].shape == (2, 3, 16, 12)

    for key in ("depth_hw", "depth_dh", "depth_wd", "cam_depth_probs"):
        probs = out[key]
        assert (probs >= 0.0).all()
        assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)), atol=1e-5)

    loss = (
        out["hw"].sum()
        + out["dh"].sum()
        + out["wd"].sum()
        + (out["depth_hw"] * torch.arange(6).float()).sum()
    )
    loss.backward()
    assert cam_tokens.grad is not None and cam_tokens.grad.abs().sum().item() > 0.0

    with pytest.raises(ValueError, match="cameras"):
        lifter(torch.randn(2, 4, 16, 96))


@pytest.mark.parametrize("use_router", [False, True])
def test_lss_tpv_jepa_model_forward_backward_and_depth_metrics(use_router: bool) -> None:
    """LssTpvJepaModel predicts latents and per-plane depth distributions cleanly."""
    import holo_plane_jepa.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "lss_tpv_jepa_probe.yaml")
    if use_router:
        cfg["model"]["predictor"] = {
            "type": "RouterCrossPlanePredictor",
            "num_modes": 4,
            "top_k": 4,
            "max_tokens_per_plane": 24,
            "context_dim": 96,
            "predictor_dim": 48,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 4.0,
            "dropout": 0.0,
            "balance_bias_strength": 2.0,
            "exploration_noise_scale": 0.5,
            "exploration_steps": 40,
            "blend_modes": False,
        }

    model = build_from_cfg(cfg["model"], MODELS)
    model.train()
    imgs = torch.randn(2, 3, 3, 32, 32)
    out = model(imgs)

    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["loss_latent"])
    assert torch.isfinite(out["loss_depth"])
    for pl in ("hw", "dh", "wd"):
        assert f"depth_kl_{pl}" in out
        assert f"depth_ent_pred_{pl}" in out
        assert f"depth_ent_tgt_{pl}" in out

    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.view_lifter.parameters())


def test_plane_collapse_evaluator_runs_on_lss_tpv_config() -> None:
    """PlaneCollapseEvaluator runs end-to-end on clean LssTpvJepaModel."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "lss_tpv_jepa_probe.yaml")
    cfg["dataset"]["num_samples"] = 16
    cfg["eval"]["val_samples"] = 8
    cfg["eval"]["jepa_steps"] = 3
    cfg["eval"]["probe_steps"] = 5
    report = PlaneCollapseEvaluator().run(cfg)
    assert len(report["jepa_losses"]) == 3
    assert "std_hw" in report and "r2_hw" in report
