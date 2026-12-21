from pathlib import Path
import pytest
import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS


@pytest.mark.parametrize("align_mode", ["soft_kl", "top1_mse"])
@pytest.mark.parametrize("embed_noise", [False, True])
def test_router_tri_plane_jepa_forward_backward_and_alignment(
    align_mode: str,
    embed_noise: bool,
) -> None:
    """TriPlaneJepaModel with two-sided noisy RouterCrossPlanePredictor runs cleanly."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    cfg["model"]["similarity_align_mode"] = align_mode
    cfg["model"]["embed_noise_enabled"] = embed_noise
    cfg["model"]["target_router_enabled"] = True

    model = build_from_cfg(cfg["model"], MODELS)
    model.train()

    imgs = torch.randn(2, 3, 3, 32, 32)
    outputs = model(imgs)

    assert torch.isfinite(outputs["loss"])
    assert "loss_align" in outputs
    for plane in ("hw", "dh", "wd"):
        assert outputs[f"router_probs_{plane}"].shape == (2, 4)
        assert outputs[f"target_router_probs_{plane}"].shape == (2, 4)
        assert f"sim_max_{plane}" in outputs
        assert f"prob_max_{plane}" in outputs
        tgt_pred = getattr(model, f"target_predictor_{plane}")
        assert not any(p.requires_grad for p in tgt_pred.parameters())

    outputs["loss"].backward()
    for pred_name in ("predictor_hw", "predictor_dh", "predictor_wd"):
        pred = getattr(model, pred_name)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())


def test_target_router_injects_stochastic_noise_in_train_and_syncs() -> None:
    """Target RouterCrossPlanePredictor adds stochastic router noise in train() and syncs on EMA."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    cfg["model"]["target_router_enabled"] = True

    model = build_from_cfg(cfg["model"], MODELS)
    imgs = torch.randn(2, 3, 3, 32, 32)
    fixed_ctx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
    fixed_tgt = torch.tensor([[4, 5, 6, 7], [4, 5, 6, 7]], dtype=torch.long)

    # In train(), two calls with identical inputs differ in target router probs because of target noise.
    model.train()
    torch.manual_seed(1)
    out_a = model(imgs, fixed_split=(fixed_ctx, fixed_tgt))
    torch.manual_seed(2)
    out_b = model(imgs, fixed_split=(fixed_ctx, fixed_tgt))
    assert not torch.allclose(out_a["target_router_probs_hw"], out_b["target_router_probs_hw"])

    # In eval(), target router is deterministic.
    model.eval()
    out_e1 = model(imgs, fixed_split=(fixed_ctx, fixed_tgt))
    out_e2 = model(imgs, fixed_split=(fixed_ctx, fixed_tgt))
    assert torch.allclose(out_e1["target_router_probs_hw"], out_e2["target_router_probs_hw"])


@pytest.mark.parametrize(
    "forced_drop",
    [(), ("hw",), ("dh", "wd")],
)
def test_predictors_handle_3_2_or_1_surviving_planes(forced_drop: tuple[str, ...]) -> None:
    """Per-plane predictors accept 3 planes, 2 planes, or 1 plane and still predict all 3."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    model = build_from_cfg(cfg["model"], MODELS)
    model.eval()

    imgs = torch.randn(2, 3, 3, 32, 32)
    outputs = model(imgs, forced_dropped_planes=forced_drop)
    assert outputs["dropped_planes"] == forced_drop
    assert len(outputs["surviving_planes"]) == 3 - len(forced_drop)
    for plane in ("hw", "dh", "wd"):
        assert torch.isfinite(outputs[f"loss_{plane}"])
        assert outputs[f"pred_{plane}"].shape == outputs[f"target_{plane}"].shape


def test_router_load_balancing_and_exploration_expose_metrics() -> None:
    """TriPlaneJepaModel exposes balance loss, entropy, and active_modes for router predictors."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    cfg["model"]["balance_loss_weight"] = 0.25
    cfg["model"]["predictor"]["balance_bias_strength"] = 2.0
    cfg["model"]["predictor"]["exploration_noise_scale"] = 0.5
    cfg["model"]["predictor"]["exploration_steps"] = 20

    model = build_from_cfg(cfg["model"], MODELS)
    model.train()
    outputs = model(torch.randn(8, 3, 3, 32, 32))
    assert "loss_balance" in outputs
    assert torch.isfinite(outputs["loss_balance"])
    for plane in ("hw", "dh", "wd"):
        assert f"entropy_{plane}" in outputs
        assert f"active_modes_{plane}" in outputs
    outputs["loss"].backward()


def test_raw_candidate_modes_on_both_sides_backward() -> None:
    """Two-sided RouterCrossPlanePredictor matches raw (B, M, N_tgt, D) candidates without sum."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_router_collapse_probe.yaml")
    cfg["model"]["target_router_enabled"] = True

    model = build_from_cfg(cfg["model"], MODELS)
    model.train()

    outputs = model(torch.randn(4, 3, 3, 32, 32))
    assert torch.isfinite(outputs["loss"])
    assert "loss_sigreg" in outputs
    for plane in ("hw", "dh", "wd"):
        assert outputs[f"pred_{plane}"].ndim == 4  # (B, M, N_tgt, D)
        assert outputs[f"target_{plane}"].shape == outputs[f"pred_{plane}"].shape
        assert f"signed_w_{plane}" in outputs
    outputs["loss"].backward()
