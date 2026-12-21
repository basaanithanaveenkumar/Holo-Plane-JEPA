"""Unit and integration tests for SadlLoss and its TriPlaneJepaModel wiring."""

from pathlib import Path

import pytest
import torch

from holo_plane_jepa.config.config_loader import ConfigLoader
from holo_plane_jepa.nn.sadl_loss import SadlLoss
from holo_plane_jepa.registries.builder import build_from_cfg
from holo_plane_jepa.registries.instances import LOSSES, MODELS


def test_sadl_loss_penalizes_collapsed_encoder_and_detaches_z() -> None:
    """SadlLoss penalizes collapsed encoder H strongly and only routes gradients to H."""
    loss_fn = build_from_cfg({"type": "SadlLoss", "eps": 1e-6, "ridge": 1e-3}, LOSSES)

    torch.manual_seed(0)
    z = torch.randn(16, 8, 32, requires_grad=True)
    # Near-constant encoder representation across batch (hidden collapse).
    h_collapsed = (torch.randn(1, 8, 32) + 1e-3 * torch.randn(16, 8, 32)).requires_grad_(True)
    h_healthy = (z.detach() * 1.5).clone().requires_grad_(True)

    out_collapsed = loss_fn(h_collapsed, z)
    out_healthy = loss_fn(h_healthy, z)

    assert torch.isfinite(out_collapsed["loss"])
    assert out_collapsed["loss"].item() > out_healthy["loss"].item()
    assert out_collapsed["supply_k"].item() < out_collapsed["demand_q"].item()

    out_collapsed["loss"].backward()
    assert h_collapsed.grad is not None and h_collapsed.grad.abs().sum().item() > 0.0
    assert z.grad is None


def test_sadl_loss_is_one_sided_and_handles_different_dims_and_reg_loss() -> None:
    """Loss is strictly zero when supply >= demand; handles D_h != D_z and reg_loss damping."""
    loss_fn = SadlLoss(eps=1e-6, ridge=1e-3)
    torch.manual_seed(1)
    z = torch.randn(24, 16)
    h_strong = z * 3.0
    out_strong = loss_fn(h_strong, z)
    assert out_strong["loss"].item() == 0.0

    # Different feature dimensions via random projection.
    proj = torch.randn(32, 16)
    h_diff = torch.randn(24, 32)
    z_diff = h_diff @ proj
    out_no_reg = loss_fn(h_diff, z_diff)
    out_with_reg = loss_fn(h_diff, z_diff, reg_loss=torch.tensor(2.0))
    assert torch.isfinite(out_no_reg["loss"])
    assert out_with_reg["demand_q"].item() < out_no_reg["demand_q"].item()


def test_sadl_loss_validates_inputs_and_small_batch() -> None:
    """Invalid configs/shapes raise ValueError; batch size 1 returns zero safely."""
    with pytest.raises(ValueError, match="eps"):
        SadlLoss(eps=0.0)
    with pytest.raises(ValueError, match="ridge"):
        SadlLoss(ridge=-1.0)

    loss_fn = SadlLoss()
    assert loss_fn(torch.randn(1, 8), torch.randn(1, 8))["loss"].item() == 0.0

    with pytest.raises(ValueError, match="Batch size mismatch"):
        loss_fn(torch.randn(4, 8), torch.randn(5, 8))
    with pytest.raises(ValueError, match="2D"):
        loss_fn(torch.randn(4, 2, 2, 8), torch.randn(4, 8))


def test_default_configs_disable_sadl_and_sigreg() -> None:
    """Tiered default configs keep both SADL and LeJEPA SIGReg disabled (0.0)."""
    repo_root = Path(__file__).resolve().parents[2]
    loader = ConfigLoader()
    for rel_path in (
        "configs/nano/tpv_jepa_256.yaml",
        "configs/base/tpv_jepa_256.yaml",
        "configs/master/tpv_jepa_256.yaml",
        "configs/smoke/tpv_jepa_smoke.yaml",
    ):
        cfg = loader.load(repo_root / rel_path)
        assert cfg["model"]["sadl_weight"] == 0.0, f"{rel_path} should disable SADL by default"
        assert cfg["model"]["sigreg_weight"] == 0.0, f"{rel_path} should disable SIGReg by default"


def test_tri_plane_jepa_sadl_disabled_and_enabled() -> None:
    """TriPlaneJepaModel disables SADL/SIGReg by default and computes SADL grads when enabled."""
    import holo_plane_jepa.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "models" / "tpv_jepa_tiny.yaml")

    model_default = build_from_cfg(cfg["model"], MODELS)
    assert model_default.sadl is None
    assert model_default.sigreg is None

    model_cfg = dict(cfg["model"])
    model_cfg["sadl_weight"] = 0.5
    model_cfg["sigreg_weight"] = 0.25
    model_enabled = build_from_cfg(model_cfg, MODELS)
    assert model_enabled.sadl is not None
    assert model_enabled.sigreg is not None

    imgs = torch.randn(4, 3, 3, 32, 32)
    out = model_enabled(imgs)
    for key in ("loss_sadl", "sadl_demand_q", "sadl_supply_k", "loss_sigreg", "loss"):
        assert key in out
        assert torch.isfinite(out[key])

    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model_enabled.backbone.parameters())
