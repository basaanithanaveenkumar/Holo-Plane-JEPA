import pytest
import torch

from holo_plane_jepa.nn.layers.attention.multi_head_cross_attention import MultiHeadCrossAttention
from holo_plane_jepa.nn.blocks.predictors.cross_plane_predictor import CrossPlanePredictor
from holo_plane_jepa.nn.layers.regularization.plane_dropout import PlaneDropout
from holo_plane_jepa.nn.blocks.lifters.tpv_view_lifter import TpvViewLifter


def test_cross_attention_output_and_details() -> None:
    """MultiHeadCrossAttention maps query + memory tensors cleanly."""
    cross_attn = MultiHeadCrossAttention(embed_dim=96, num_heads=4)
    queries = torch.randn(2, 12, 96)
    memory = torch.randn(2, 20, 96)

    out = cross_attn(queries, memory)
    assert out.shape == (2, 12, 96)

    details = cross_attn(queries, memory, return_details=True)
    assert set(details.keys()) == {"q", "key", "value", "weights", "out"}
    assert details["weights"].shape == (2, 4, 12, 20)

    # Strong negative bias on columns >= 10 should suppress their attention weights.
    bias = torch.zeros(1, 1, 12, 20)
    bias[:, :, :, 10:] = -1e4
    biased_details = cross_attn(queries, memory, attn_bias=bias, return_details=True)
    assert biased_details["weights"][:, :, :, 10:].max().item() < 1e-3


def test_tpv_view_lifter_produces_three_orthogonal_planes() -> None:
    """TpvViewLifter lifts multi-camera tokens onto HW, DH, and WD planes."""
    lifter = TpvViewLifter(
        num_cams=3,
        tpv_h=4,
        tpv_w=6,
        tpv_z=2,
        embed_dim=96,
        num_heads=4,
        depth=2,
    )
    cam_tokens = torch.randn(2, 3, 16, 96, requires_grad=True)
    planes = lifter(cam_tokens)

    assert set(planes.keys()) == {"hw", "dh", "wd"}
    assert planes["hw"].shape == (2, 24, 96)
    assert planes["dh"].shape == (2, 8, 96)
    assert planes["wd"].shape == (2, 12, 96)

    (planes["hw"].sum() + planes["dh"].sum() + planes["wd"].sum()).backward()
    assert cam_tokens.grad is not None
    assert not hasattr(lifter, "out_norm")


def test_tpv_view_lifter_rejects_wrong_camera_count() -> None:
    """Mismatched camera count raises an explicit ValueError."""
    lifter = TpvViewLifter(num_cams=3, tpv_h=4, tpv_w=4, tpv_z=2, embed_dim=64, num_heads=4)
    with pytest.raises(ValueError, match="cameras"):
        lifter(torch.randn(2, 4, 16, 64))


def test_plane_dropout_drops_at_most_one_plane_in_train_and_none_in_eval() -> None:
    """PlaneDropout supports 1-to-2 plane drops in train() and drops 0 in eval()."""
    drop = PlaneDropout(embed_dim=64, drop_prob=1.0, min_drop=1, max_drop=2)
    planes = {
        "hw": torch.ones(2, 16, 64),
        "dh": torch.ones(2, 8, 64),
        "wd": torch.ones(2, 8, 64),
    }

    drop.train()
    seen_counts: set[int] = set()
    for seed in range(20):
        torch.manual_seed(seed)
        out_train, dropped = drop(planes)
        assert 1 <= len(dropped) <= 2
        seen_counts.add(len(dropped))
        surviving = [name for name in ("hw", "dh", "wd") if name not in dropped]
        assert 1 <= len(surviving) <= 2
        for name in surviving:
            assert torch.allclose(out_train[name], planes[name])

    assert seen_counts == {1, 2}

    drop.eval()
    out_eval, dropped_eval = drop(planes)
    assert dropped_eval == ()
    for name in ("hw", "dh", "wd"):
        assert torch.allclose(out_eval[name], planes[name])


def test_cross_plane_predictor_predicts_target_plane_latents() -> None:
    """CrossPlanePredictor predicts target latents from cross-plane context."""
    predictor = CrossPlanePredictor(
        max_tokens_per_plane=24,
        context_dim=96,
        predictor_dim=64,
        depth=2,
        num_heads=4,
    )
    ctx_tokens = torch.randn(2, 18, 96)
    ctx_plane_ids = torch.zeros(2, 18, dtype=torch.long)
    ctx_plane_ids[:, 8:14] = 1
    ctx_plane_ids[:, 14:] = 2
    ctx_pos_ids = torch.arange(18).unsqueeze(0).expand(2, -1)
    tgt_pos_ids = torch.tensor([[0, 2, 5], [1, 3, 7]], dtype=torch.long)

    pred = predictor(
        context_tokens=ctx_tokens,
        context_plane_ids=ctx_plane_ids,
        context_pos_ids=ctx_pos_ids,
        target_plane_id=1,
        target_pos_ids=tgt_pos_ids,
    )
    assert pred.shape == (2, 3, 96)
