"""Unit and boundary tests for Package 2 (`nn/layers/`) and Package 3 (`nn/blocks/`).

Written strictly from `docs/refactor_map.md` and Package 2/3 AST stubs.
Uses fixed seeds, small CPU tensors only, and no network access.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import holo_plane_jepa.nn.blocks
import holo_plane_jepa.nn.layers  # noqa: F401
from holo_plane_jepa.core import BLOCKS, LAYERS, build_from_cfg
from holo_plane_jepa.nn.blocks import (
    CrossPlanePredictor,
    JepaPredictor,
    RouterCrossPlanePredictor,
    SinkhornCrossPlanePredictor,
    TpvTemporalSelfAttention,
    TpvViewLifter,
    TransformerBlock,
    VisionTransformer,
)
from holo_plane_jepa.nn.layers import (
    FeedForward,
    LearnedGaussianNoise,
    MultiHeadCrossAttention,
    MultiHeadSelfAttention,
    NoiseBestKRouter,
    PatchEmbed,
    PlaneDropout,
    PlaneProbe,
    SinkhornTokenRouter,
    TriPlanePillarProjector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NN_LAYERS_DIR = REPO_ROOT / "src" / "holo_plane_jepa" / "nn" / "layers"
NN_BLOCKS_DIR = REPO_ROOT / "src" / "holo_plane_jepa" / "nn" / "blocks"


def _resolve_imported_modules(py_file: Path, src_pkg_root: Path) -> list[str]:
    """Parse ONLY AST import statements in ``py_file`` and return resolved module names."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    rel_parts = py_file.relative_to(src_pkg_root).with_suffix("").parts
    pkg_parts = rel_parts if py_file.name == "__init__.py" else rel_parts[:-1]

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = pkg_parts[:-up] if up > 0 else pkg_parts
                base = ".".join(("holo_plane_jepa", *base_parts))
                target = f"{base}.{node.module}" if node.module else base
                imported.append(target)
                for alias in node.names:
                    imported.append(f"{target}.{alias.name}")
            elif node.module is not None:
                imported.append(node.module)
                for alias in node.names:
                    imported.append(f"{node.module}.{alias.name}")
    return imported


def test_all_ten_layers_registered_and_buildable_via_build_from_cfg() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.2: all 10 layers register in `LAYERS`.

    Verifies every layer key exists in `LAYERS` and instantiates the exact class via
    `build_from_cfg`. Tolerance: exact identity (`is` / `isinstance`).
    """
    torch.manual_seed(42)
    layer_cfgs: list[tuple[dict[str, object], type]] = [
        ({"type": "MultiHeadSelfAttention", "embed_dim": 32, "num_heads": 4}, MultiHeadSelfAttention),
        ({"type": "MultiHeadCrossAttention", "embed_dim": 32, "num_heads": 4}, MultiHeadCrossAttention),
        ({"type": "PatchEmbed", "img_size": 16, "patch_size": 4, "in_channels": 3, "embed_dim": 32}, PatchEmbed),
        ({"type": "FeedForward", "embed_dim": 32, "mlp_ratio": 2.0}, FeedForward),
        ({"type": "PlaneDropout", "embed_dim": 32}, PlaneDropout),
        ({"type": "LearnedGaussianNoise", "embed_dim": 32, "enabled": True}, LearnedGaussianNoise),
        ({"type": "NoiseBestKRouter", "in_dim": 32, "num_modes": 4}, NoiseBestKRouter),
        ({"type": "SinkhornTokenRouter", "in_dim": 32, "num_modes": 4}, SinkhornTokenRouter),
        ({"type": "PlaneProbe", "num_tokens": 8, "embed_dim": 32, "out_dim": 3}, PlaneProbe),
        ({"type": "TriPlanePillarProjector", "focal_length": 1.6, "spatial_bias_scale": 8.0}, TriPlanePillarProjector),
    ]
    assert len(layer_cfgs) == 10
    for cfg, expected_cls in layer_cfgs:
        name = str(cfg["type"])
        assert name in LAYERS
        module = build_from_cfg(cfg, LAYERS)
        assert isinstance(module, expected_cls)


def test_all_eight_blocks_registered_and_buildable_via_build_from_cfg() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & 3.2: all 8 blocks register in `BLOCKS`.

    Verifies every block key exists in `BLOCKS` and instantiates the exact class via
    `build_from_cfg`. Tolerance: exact identity (`is` / `isinstance`).
    """
    torch.manual_seed(42)
    block_cfgs: list[tuple[dict[str, object], type]] = [
        ({"type": "TransformerBlock", "embed_dim": 32, "num_heads": 4, "mlp_ratio": 2.0}, TransformerBlock),
        (
            {
                "type": "VisionTransformer",
                "img_size": 16,
                "patch_size": 4,
                "in_channels": 3,
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 4,
            },
            VisionTransformer,
        ),
        ({"type": "TpvTemporalSelfAttention", "embed_dim": 32, "num_heads": 4, "mlp_ratio": 2.0}, TpvTemporalSelfAttention),
        (
            {
                "type": "TpvViewLifter",
                "num_cams": 3,
                "tpv_h": 4,
                "tpv_w": 4,
                "tpv_z": 2,
                "embed_dim": 32,
                "num_heads": 4,
                "depth": 1,
            },
            TpvViewLifter,
        ),
        (
            {
                "type": "JepaPredictor",
                "num_patches": 16,
                "context_dim": 32,
                "predictor_dim": 16,
                "depth": 1,
                "num_heads": 4,
            },
            JepaPredictor,
        ),
        (
            {
                "type": "CrossPlanePredictor",
                "max_tokens_per_plane": 16,
                "context_dim": 32,
                "predictor_dim": 16,
                "depth": 1,
                "num_heads": 4,
            },
            CrossPlanePredictor,
        ),
        (
            {
                "type": "RouterCrossPlanePredictor",
                "num_modes": 4,
                "top_k": 2,
                "max_tokens_per_plane": 16,
                "context_dim": 32,
                "predictor_dim": 16,
                "depth": 1,
                "num_heads": 4,
            },
            RouterCrossPlanePredictor,
        ),
        (
            {
                "type": "SinkhornCrossPlanePredictor",
                "num_modes": 4,
                "max_tokens_per_plane": 16,
                "context_dim": 32,
                "predictor_dim": 16,
                "depth": 1,
                "num_heads": 4,
            },
            SinkhornCrossPlanePredictor,
        ),
    ]
    assert len(block_cfgs) == 8
    for cfg, expected_cls in block_cfgs:
        name = str(cfg["type"])
        assert name in BLOCKS
        module = build_from_cfg(cfg, BLOCKS)
        assert isinstance(module, expected_cls)


def test_strict_layer_import_boundaries_via_ast() -> None:
    """Checks `docs/refactor_map.md` Sec. 2.4 & `AGENTS.md`: strict layer import boundaries.

    Parses ONLY AST import statements under `nn/layers` and `nn/blocks` to verify:
    - `nn/layers` never imports `nn/blocks`, `nn/models`, `models`, `training`,
      `evaluation`, `visualization`, `cli`, `data`, `datasets`, or `hub`.
    - `nn/blocks` never imports `nn/models`, `models`, `training`, `evaluation`,
      `visualization`, `cli`, `data`, `datasets`, or `hub`.
    """
    src_pkg_root = REPO_ROOT / "src" / "holo_plane_jepa"
    layers_files = sorted(NN_LAYERS_DIR.rglob("*.py"))
    blocks_files = sorted(NN_BLOCKS_DIR.rglob("*.py"))
    assert len(layers_files) >= 10
    assert len(blocks_files) >= 8

    forbidden_for_layers = (
        "holo_plane_jepa.nn.blocks",
        "holo_plane_jepa.nn.models",
        "holo_plane_jepa.models",
        "holo_plane_jepa.training",
        "holo_plane_jepa.evaluation",
        "holo_plane_jepa.visualization",
        "holo_plane_jepa.cli",
        "holo_plane_jepa.data",
        "holo_plane_jepa.datasets",
        "holo_plane_jepa.hub",
    )
    forbidden_for_blocks = (
        "holo_plane_jepa.nn.models",
        "holo_plane_jepa.models",
        "holo_plane_jepa.training",
        "holo_plane_jepa.evaluation",
        "holo_plane_jepa.visualization",
        "holo_plane_jepa.cli",
        "holo_plane_jepa.data",
        "holo_plane_jepa.datasets",
        "holo_plane_jepa.hub",
    )

    for py_file in layers_files:
        for mod in _resolve_imported_modules(py_file, src_pkg_root):
            assert not mod.startswith(forbidden_for_layers), f"{py_file} imports forbidden module {mod}"

    for py_file in blocks_files:
        for mod in _resolve_imported_modules(py_file, src_pkg_root):
            assert not mod.startswith(forbidden_for_blocks), f"{py_file} imports forbidden module {mod}"


def test_triplane_pillar_projector_geometry_orthonormality_and_sampling() -> None:
    """Checks `triplane_pillar_projector.pyi`: geometry shapes, R^T R == I, sampling & grads.

    Tolerances:
    - Camera rig orthonormality (`R^T R == I` and `R R^T == I`): `atol=1e-5` (float32 trig).
    - Gradients: finite and non-None on `tagged_cams`.
    """
    torch.manual_seed(42)
    projector = TriPlanePillarProjector(focal_length=1.6, spatial_bias_scale=8.0)

    tpv_h, tpv_w, tpv_z, num_ref_pts = 4, 5, 2, 3
    n_tpv = tpv_h * tpv_w + tpv_z * tpv_h + tpv_w * tpv_z
    ref_pts, coords_2d = projector.build_tpv_reference_geometry(
        tpv_h=tpv_h,
        tpv_w=tpv_w,
        tpv_z=tpv_z,
        bound=0.65,
        num_ref_pts=num_ref_pts,
    )
    assert ref_pts.shape == (n_tpv, num_ref_pts, 3)
    assert coords_2d.shape == (n_tpv, 2)
    assert torch.isfinite(ref_pts).all()
    assert torch.isfinite(coords_2d).all()

    num_cams = 3
    origins, rights, ups, forwards = projector.build_camera_rig(num_cams=num_cams)
    assert origins.shape == (num_cams, 3)
    assert rights.shape == (num_cams, 3)
    assert ups.shape == (num_cams, 3)
    assert forwards.shape == (num_cams, 3)

    rot = torch.stack([rights, ups, forwards], dim=-1)  # (N_cam, 3, 3)
    eye = torch.eye(3).unsqueeze(0).expand(num_cams, -1, -1)
    assert torch.allclose(rot.transpose(-1, -2) @ rot, eye, atol=1e-5)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-5)

    uv, valid = projector.project_to_cameras(ref_pts, origins, rights, ups, forwards)
    assert uv.shape == (num_cams, n_tpv, num_ref_pts, 2)
    assert valid.shape == (num_cams, n_tpv, num_ref_pts)
    assert valid.dtype == torch.bool
    assert valid.any()

    grid_h, grid_w = 4, 4
    n_img = grid_h * grid_w
    patch_uv, spatial_bias, out_h, out_w = projector.compute_patch_uv_and_bias(num_cams, n_img, uv, valid)
    assert out_h == grid_h
    assert out_w == grid_w
    assert patch_uv.shape == (n_img, 2)
    assert spatial_bias.shape == (1, 1, n_tpv, num_cams * n_img)
    assert torch.isfinite(spatial_bias).all()

    tagged_cams = torch.randn(2, num_cams, n_img, 32, requires_grad=True)
    sampled = projector(tagged_cams, uv, valid, grid_h, grid_w)
    assert sampled.shape == (2, n_tpv, 32)
    assert torch.isfinite(sampled).all()

    sampled.sum().backward()
    assert tagged_cams.grad is not None
    assert torch.isfinite(tagged_cams.grad).all()
    assert tagged_cams.grad.abs().sum().item() > 0.0


def test_triplane_pillar_projector_invalid_inputs_raise_value_error() -> None:
    """Checks `triplane_pillar_projector.pyi`: `focal_length <= 0` and non-grid `n_img` raise `ValueError`."""
    with pytest.raises(ValueError):
        TriPlanePillarProjector(focal_length=0.0)
    with pytest.raises(ValueError):
        TriPlanePillarProjector(focal_length=-1.5)

    projector = TriPlanePillarProjector(focal_length=1.6)
    ref_pts, _ = projector.build_tpv_reference_geometry(2, 2, 2, bound=0.5, num_ref_pts=2)
    origins, rights, ups, forwards = projector.build_camera_rig(3)
    uv, valid = projector.project_to_cameras(ref_pts, origins, rights, ups, forwards)

    with pytest.raises(ValueError):
        projector.compute_patch_uv_and_bias(num_cams=3, n_img=10, uv=uv, valid=valid)


def test_triplane_pillar_projector_exact_uv_sign_and_quadrant_sampling() -> None:
    """Checks `TriPlanePillarProjector.project_to_cameras` and `forward` image-coordinate sign convention.

    Verifies that a 3D point above the camera center (`+up`) projects to negative `v` in image
    coordinates (`v = -f * y_cam / z_cam`), a point below projects to positive `v`, and bilinear
    sampling reads the matching quadrant of a spatially asymmetric `4x4` camera feature map.
    Tolerance: `atol=1e-6` for analytical pinhole projection and `atol=1e-5` for float32 `grid_sample`.
    """
    torch.manual_seed(42)
    focal_length = 1.6
    projector = TriPlanePillarProjector(focal_length=focal_length, spatial_bias_scale=8.0)

    origins = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    rights = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    ups = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
    forwards = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)

    # Depth z = focal_length so projected (u, v) = (x, -y) exactly.
    ref_pts = torch.tensor(
        [
            [[0.5, 0.5, focal_length]],   # above-right -> top-right (u=+0.5, v=-0.5)
            [[-0.5, 0.5, focal_length]],  # above-left  -> top-left  (u=-0.5, v=-0.5)
            [[0.5, -0.5, focal_length]],  # below-right -> bot-right (u=+0.5, v=+0.5)
            [[-0.5, -0.5, focal_length]], # below-left  -> bot-left  (u=-0.5, v=+0.5)
        ],
        dtype=torch.float32,
    )
    uv, valid = projector.project_to_cameras(ref_pts, origins, rights, ups, forwards)
    assert uv.shape == (1, 4, 1, 2)
    assert valid.shape == (1, 4, 1)
    assert valid.all()

    expected_uv = torch.tensor(
        [
            [0.5, -0.5],
            [-0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ],
        dtype=torch.float32,
    )
    assert uv[0, 0, 0, 1].item() < 0.0
    assert uv[0, 2, 0, 1].item() > 0.0
    assert torch.allclose(uv[0, :, 0, :], expected_uv, atol=1e-6)

    # Asymmetric 4x4 feature map: ch0 = +1 top / -1 bottom, ch1 = -1 left / +1 right.
    grid_h, grid_w = 4, 4
    feat_grid = torch.zeros(grid_h, grid_w, 2, dtype=torch.float32)
    feat_grid[:2, :, 0] = 1.0
    feat_grid[2:, :, 0] = -1.0
    feat_grid[:, :2, 1] = -1.0
    feat_grid[:, 2:, 1] = 1.0
    tagged_cams = feat_grid.reshape(1, 1, grid_h * grid_w, 2)

    sampled = projector(tagged_cams, uv, valid, grid_h=grid_h, grid_w=grid_w)
    assert sampled.shape == (1, 4, 2)
    expected_sampled = torch.tensor(
        [
            [1.0, 1.0],   # top-right
            [1.0, -1.0],  # top-left
            [-1.0, 1.0],  # bottom-right
            [-1.0, -1.0], # bottom-left
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(sampled[0], expected_sampled, atol=1e-5)


def test_tpv_view_lifter_determinism_and_gradient_flow() -> None:
    """Checks `tpv_view_lifter.pyi`: fixed-seed determinism (`atol=0.0`) and gradient flow.

    Tolerance: `atol=0.0` for identical CPU seed runs.
    """
    outs: list[dict[str, torch.Tensor]] = []
    for _ in range(2):
        torch.manual_seed(123)
        lifter = TpvViewLifter(
            num_cams=3,
            tpv_h=4,
            tpv_w=4,
            tpv_z=2,
            embed_dim=32,
            num_heads=4,
            depth=2,
        )
        lifter.eval()
        cam_tokens = torch.randn(2, 3, 16, 32)
        outs.append(lifter(cam_tokens))

    for plane in ("hw", "dh", "wd"):
        assert torch.equal(outs[0][plane], outs[1][plane])

    torch.manual_seed(123)
    lifter = TpvViewLifter(
        num_cams=3,
        tpv_h=4,
        tpv_w=4,
        tpv_z=2,
        embed_dim=32,
        num_heads=4,
        depth=2,
    )
    lifter.train()
    cam_tokens = torch.randn(2, 3, 16, 32, requires_grad=True)
    planes = lifter(cam_tokens)
    loss = planes["hw"].sum() + planes["dh"].sum() + planes["wd"].sum()
    loss.backward()

    assert cam_tokens.grad is not None
    assert torch.isfinite(cam_tokens.grad).all()
    assert cam_tokens.grad.abs().sum().item() > 0.0
    for name, param in lifter.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_tpv_temporal_self_attention_determinism_and_gradient_flow() -> None:
    """Checks `tpv_temporal_self_attention.pyi`: `forward` & `forward_sequence`, determinism, grads.

    Tolerance: `atol=0.0` for identical CPU seed runs.
    """
    seq_runs: list[torch.Tensor] = []
    for _ in range(2):
        torch.manual_seed(77)
        tsa = TpvTemporalSelfAttention(embed_dim=32, num_heads=4, mlp_ratio=2.0)
        tsa.eval()
        plane_seq = torch.randn(2, 4, 12, 32)
        seq_runs.append(tsa.forward_sequence(plane_seq))

    assert seq_runs[0].shape == (2, 4, 12, 32)
    assert torch.equal(seq_runs[0], seq_runs[1])

    torch.manual_seed(77)
    tsa = TpvTemporalSelfAttention(embed_dim=32, num_heads=4, mlp_ratio=2.0)
    tsa.train()

    curr = torch.randn(2, 12, 32, requires_grad=True)
    prev = torch.randn(2, 12, 32, requires_grad=True)
    out_step = tsa(curr, prev_plane=prev)
    assert out_step.shape == (2, 12, 32)
    out_step.sum().backward()
    assert curr.grad is not None and torch.isfinite(curr.grad).all()
    assert prev.grad is not None and torch.isfinite(prev.grad).all()

    tsa.zero_grad()
    plane_seq = torch.randn(2, 3, 12, 32, requires_grad=True)
    out_seq = tsa.forward_sequence(plane_seq)
    out_seq.sum().backward()
    assert plane_seq.grad is not None
    assert torch.isfinite(plane_seq.grad).all()
    assert plane_seq.grad.abs().sum().item() > 0.0
    for name, param in tsa.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_layers_shapes_errors_and_gradients() -> None:
    """Checks remaining Package 2 layer stubs: `PlaneProbe`, `PatchEmbed`, `LearnedGaussianNoise`, `SinkhornTokenRouter`."""
    torch.manual_seed(99)

    probe = PlaneProbe(num_tokens=8, embed_dim=16, out_dim=3)
    p_in = torch.randn(2, 8, 16, requires_grad=True)
    p_out = probe(p_in)
    assert p_out.shape == (2, 3)
    p_out.sum().backward()
    assert p_in.grad is not None and torch.isfinite(p_in.grad).all()

    patch = PatchEmbed(img_size=16, patch_size=4, in_channels=3, embed_dim=24)
    img = torch.randn(2, 3, 16, 16, requires_grad=True)
    tok = patch(img)
    assert tok.shape == (2, 16, 24)
    tok.sum().backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()

    lgn_disabled = LearnedGaussianNoise(embed_dim=16, enabled=False)
    lgn_disabled.train()
    x_clean = torch.ones(2, 6, 16)
    out_dis, std_dis = lgn_disabled(x_clean)
    assert torch.equal(out_dis, x_clean)
    assert torch.isfinite(std_dis)
    assert std_dis.item() >= 0.0

    sinkhorn = SinkhornTokenRouter(in_dim=16, num_modes=4, temperature=0.5, num_iters=6)
    s_in = torch.randn(2, 8, 16, requires_grad=True)
    s_out = sinkhorn(s_in)
    assert s_out["token_probs"].shape == (2, 8, 4)
    assert torch.allclose(s_out["token_probs"].sum(dim=-1), torch.ones(2, 8), atol=1e-5)
    s_out["token_probs"].sum().backward()
    assert s_in.grad is not None and torch.isfinite(s_in.grad).all()


def test_jepa_predictor_shapes_and_gradient_flow() -> None:
    """Checks `jepa_predictor.pyi`: predicts target latents with gradients to context tokens."""
    torch.manual_seed(11)
    pred = JepaPredictor(
        num_patches=16,
        context_dim=32,
        predictor_dim=16,
        depth=1,
        num_heads=4,
    )
    ctx_tokens = torch.randn(2, 6, 32, requires_grad=True)
    ctx_idx = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 11]], dtype=torch.long)
    tgt_idx = torch.tensor([[6, 7, 8], [0, 2, 4]], dtype=torch.long)

    out = pred(ctx_tokens, ctx_idx, tgt_idx)
    assert out.shape == (2, 3, 32)
    out.sum().backward()
    assert ctx_tokens.grad is not None
    assert torch.isfinite(ctx_tokens.grad).all()
