from pathlib import Path
import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS


def test_tri_plane_jepa_end_to_end_with_three_predictors_and_ema_toggle() -> None:
    """TriPlaneJepaModel runs multi-camera TPV lifting, PlaneDropout, 3 predictors, and EMA/non-EMA."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_smoke_test.yaml")

    model = build_from_cfg(cfg["model"], MODELS)
    model.train()

    optimizer = torch.optim.AdamW(
        list(model.backbone.parameters())
        + list(model.view_lifter.parameters())
        + list(model.plane_dropout.parameters())
        + list(model.predictor_hw.parameters())
        + list(model.predictor_dh.parameters())
        + list(model.predictor_wd.parameters()),
        lr=cfg["experiment"]["learning_rate"],
    )
    optimizer.zero_grad()

    # Multi-camera Physical AI input: (B=2, N_cam=3, C=3, H=32, W=32)
    multi_cam_images = torch.randn(2, 3, 3, 32, 32)
    outputs = model(multi_cam_images)

    assert torch.isfinite(outputs["loss"])
    for plane in ("hw", "dh", "wd"):
        assert f"loss_{plane}" in outputs
        assert f"pred_{plane}" in outputs
        assert f"target_{plane}" in outputs
        assert outputs[f"pred_{plane}"].shape == outputs[f"target_{plane}"].shape

    outputs["loss"].backward()

    for pred_name in ("predictor_hw", "predictor_dh", "predictor_wd"):
        predictor = getattr(model, pred_name)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in predictor.parameters())

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.view_lifter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters())
    assert not any(p.requires_grad for p in model.target_backbone.parameters())
    assert not any(p.requires_grad for p in model.target_view_lifter.parameters())

    optimizer.step()

    # Check EMA mode (use_ema=True): target moves partway toward online weights.
    model.use_ema = True
    before_tgt = next(model.target_backbone.parameters()).detach().clone()
    online_param = next(model.backbone.parameters()).detach().clone()
    model.update_target_encoder()
    after_tgt = next(model.target_backbone.parameters()).detach()
    assert not torch.allclose(before_tgt, after_tgt)
    assert not torch.allclose(after_tgt, online_param)

    # Check non-EMA mode (use_ema=False): direct weight sync (momentum=0.0).
    model.use_ema = False
    model.update_target_encoder()
    synced_tgt = next(model.target_backbone.parameters()).detach()
    assert torch.allclose(synced_tgt, online_param)
