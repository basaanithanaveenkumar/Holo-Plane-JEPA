from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.losses.objectives.relaxed_wta_loss import RelaxedWtaLoss
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import LOSSES, MODELS


def test_relaxed_wta_loss_value_and_gradient_routing() -> None:
    """RelaxedWtaLoss matches (1 - eps)*min + eps*mean and routes (1 - eps + eps/M) grad to winner."""
    loss_fn = build_from_cfg({"type": "RelaxedWtaLoss", "epsilon": 0.08, "beta": 1.0}, LOSSES)

    # Batch 1, 4 modes, 2 tokens, dim 4. Mode 2 is closest to zero target.
    preds = torch.zeros(1, 4, 2, 4, requires_grad=True)
    with torch.no_grad():
        preds[0, 0].fill_(2.0)
        preds[0, 1].fill_(3.0)
        preds[0, 2].fill_(1.2)
        preds[0, 3].fill_(4.0)
    target = torch.zeros(1, 2, 4)

    out = loss_fn(preds, target)
    per_mode = torch.stack([F.smooth_l1_loss(preds[0, m], target[0]) for m in range(4)])
    expected = 0.92 * per_mode.min() + 0.08 * per_mode.mean()
    assert torch.allclose(out["loss"], expected, atol=1e-6)
    assert out["best_idx"].tolist() == [2]

    out["loss"].backward()
    winner_grad = preds.grad[0, 2].abs().sum().item()
    loser_grad = preds.grad[0, 0].abs().sum().item()
    assert winner_grad > loser_grad * 10.0

    with pytest.raises(ValueError, match="4D"):
        loss_fn(torch.randn(2, 4, 8), torch.randn(2, 8))
    with pytest.raises(ValueError, match="epsilon"):
        RelaxedWtaLoss(epsilon=1.5)


def test_tri_plane_jepa_with_wta_matcher_backward() -> None:
    """TriPlaneJepaModel with matcher_mode='wta' runs forward and backward cleanly."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_wta_long_probe.yaml")
    model = build_from_cfg(cfg["model"], MODELS)
    model.train()

    imgs = torch.randn(2, 3, 3, 32, 32)
    out = model(imgs)
    assert torch.isfinite(out["loss"])
    for plane in ("hw", "dh", "wd"):
        assert out[f"pred_{plane}"].ndim == 4
        assert out[f"pred_{plane}"].shape[1] == 4
        assert f"wta_best_idx_{plane}" in out

    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor_hw.parameters())
