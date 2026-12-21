"""Tests for 256-channel granular TPV hyperparameter configs."""

from pathlib import Path

import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS


def test_granular_256_config_shapes_and_backward() -> None:
    """tpv_jepa_granular_256_probe.yaml builds a 256-channel granular TPV model and runs backward."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "tpv_jepa_granular_256_probe.yaml")

    assert cfg["model"]["backbone"]["embed_dim"] == 256
    assert cfg["model"]["view_lifter"]["embed_dim"] == 256
    assert cfg["model"]["view_lifter"]["tpv_h"] == 12
    assert cfg["model"]["view_lifter"]["tpv_w"] == 12
    assert cfg["model"]["view_lifter"]["tpv_z"] == 8
    assert cfg["model"]["predictor"]["context_dim"] == 256
    assert cfg["model"]["predictor"]["max_tokens_per_plane"] == 144

    model = build_from_cfg(cfg["model"], MODELS)
    imgs = torch.randn(2, 3, 3, 64, 64)
    out = model(imgs)
    assert out["lifted_planes"]["hw"].shape == (2, 144, 256)
    assert out["lifted_planes"]["dh"].shape == (2, 96, 256)
    assert out["lifted_planes"]["wd"].shape == (2, 96, 256)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_hale_wam_style_tiered_configs_load_and_build() -> None:
    """Self-contained nano, base, master, and smoke configs load and build 256-ch models."""
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    expected = {
        "configs/nano/tpv_jepa_256.yaml": (12, 12, 8, 144),
        "configs/base/tpv_jepa_256.yaml": (16, 16, 8, 256),
        "configs/master/tpv_jepa_256.yaml": (24, 24, 12, 576),
        "configs/smoke/tpv_jepa_smoke.yaml": (12, 12, 8, 144),
    }
    for rel_path, (h, w, z, max_tok) in expected.items():
        cfg = ConfigLoader().load(repo_root / rel_path)
        assert cfg["model"]["backbone"]["embed_dim"] == 256
        assert cfg["model"]["view_lifter"]["embed_dim"] == 256
        assert (
            cfg["model"]["view_lifter"]["tpv_h"],
            cfg["model"]["view_lifter"]["tpv_w"],
            cfg["model"]["view_lifter"]["tpv_z"],
        ) == (h, w, z)
        assert cfg["model"]["predictor"]["max_tokens_per_plane"] == max_tok
        model = build_from_cfg(cfg["model"], MODELS)
        assert model.view_lifter.hw_tokens == h * w

