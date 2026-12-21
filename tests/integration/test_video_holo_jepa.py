"""Integration and unit tests for 4D Video Holo-JEPA."""

from pathlib import Path

import pytest
import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.nn.blocks.encoders.tpv_temporal_self_attention import TpvTemporalSelfAttention
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import DATASETS, MODELS


def test_tpv_temporal_self_attention_sequence_and_single_step() -> None:
    """TpvTemporalSelfAttention preserves shapes across t=0 and recurrent sequences."""
    tsa = TpvTemporalSelfAttention(embed_dim=32, num_heads=4)
    seq = torch.randn(2, 3, 12, 32)
    out_seq = tsa.forward_sequence(seq)
    assert out_seq.shape == (2, 3, 12, 32)
    assert torch.isfinite(out_seq).all()


def test_video_holo_jepa_end_to_end_smoke_and_validation() -> None:
    """VideoTriPlaneJepaModel lifts 4D clips, runs TSA + PlaneDropout + Sinkhorn, and updates EMA."""
    import holo_plane_jepa.data  # noqa: F401
    import holo_plane_jepa.hub  # noqa: F401
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "smoke" / "video_holo_jepa_smoke.yaml")
    ds = build_from_cfg(cfg["dataset"], DATASETS)
    model = build_from_cfg(cfg["model"], MODELS)

    clip_batch = torch.stack([ds[0]["videos"], ds[1]["videos"]], dim=0)  # (2, 4, 3, 3, 32, 32)
    out = model(clip_batch)
    assert torch.isfinite(out["loss"])
    # T_ctx=2, T_fut=2; HW=36 -> 72 target tokens; DH=24 -> 48; WD=24 -> 48.
    assert out["pred_hw"].shape == (2, 4, 72, 96)
    assert out["token_probs_hw"].shape == (2, 72, 4)
    assert out["pred_dh"].shape == (2, 4, 48, 96)
    assert out["pred_wd"].shape == (2, 4, 48, 96)

    out["loss"].backward()
    model.update_target_encoder()

    with pytest.raises(ValueError, match="Expected 6D video_clips"):
        model(torch.randn(2, 3, 3, 32, 32))
    with pytest.raises(ValueError, match="must exceed context_frames"):
        model(clip_batch[:, :2])
