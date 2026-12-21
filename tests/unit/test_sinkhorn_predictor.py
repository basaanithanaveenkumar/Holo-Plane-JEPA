"""Unit and integration tests for SinkhornTokenRouter and SinkhornCrossPlanePredictor."""

from pathlib import Path

import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.nn.blocks.predictors.sinkhorn_cross_plane_predictor import SinkhornCrossPlanePredictor
from holo_plane_jepa.nn.layers.routing.sinkhorn_token_router import SinkhornTokenRouter
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS


def test_sinkhorn_token_router_balances_modes_even_with_skewed_bias() -> None:
    """SinkhornTokenRouter outputs per-token probs summing to 1 and equal 1/M mode load."""
    router = SinkhornTokenRouter(in_dim=32, num_modes=4, temperature=0.5, num_iters=8)
    with torch.no_grad():
        router.gate_linear.bias.copy_(torch.tensor([10.0, -5.0, -5.0, -5.0]))
    feats = torch.randn(3, 16, 32)
    out = router(feats)
    probs = out["token_probs"]  # (3, 16, 4)

    assert probs.shape == (3, 16, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, 16), atol=1e-5)
    mode_means = probs.mean(dim=(0, 1))
    assert torch.allclose(mode_means, torch.full((4,), 0.25), atol=1e-2)
    assert float(out["active_modes"].item()) == 4.0


def test_sinkhorn_cross_plane_predictor_shared_trunk_outputs() -> None:
    """SinkhornCrossPlanePredictor returns mode_preds (B, M, N_tgt, D) and token_probs (B, N_tgt, M)."""
    pred = SinkhornCrossPlanePredictor(
        num_modes=4,
        max_tokens_per_plane=24,
        context_dim=32,
        predictor_dim=16,
        depth=1,
        num_heads=4,
    )
    ctx = torch.randn(2, 10, 32)
    ctx_planes = torch.zeros(2, 10, dtype=torch.long)
    ctx_pos = torch.arange(10).unsqueeze(0).expand(2, -1)
    tgt_pos = torch.arange(6).unsqueeze(0).expand(2, -1)

    details = pred(ctx, ctx_planes, ctx_pos, target_plane_id=0, target_pos_ids=tgt_pos, return_details=True)
    assert details["mode_preds"].shape == (2, 4, 6, 32)
    assert details["token_probs"].shape == (2, 6, 4)
    assert details["router_probs"].shape == (2, 4)


def test_tri_plane_jepa_with_sinkhorn_smoke_config() -> None:
    """configs/smoke/tpv_jepa_smoke.yaml runs forward + backward with per-token Sinkhorn probs."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "smoke" / "tpv_jepa_smoke.yaml")
    model = build_from_cfg(cfg["model"], MODELS)
    imgs = torch.randn(2, 3, 3, 64, 64)
    out = model(imgs)
    assert torch.isfinite(out["loss"])
    for plane, n_tgt in (("hw", 72), ("dh", 48), ("wd", 48)):
        assert out[f"token_probs_{plane}"].shape == (2, n_tgt, 4)
        assert out[f"pred_{plane}"].shape == (2, 4, n_tgt, 256)
    out["loss"].backward()
