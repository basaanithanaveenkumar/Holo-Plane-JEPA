"""Unit tests for TpvDiagnosticsVisualizer debugging suite."""

import torch

from holo_plane_jepa.nn.blocks.lifters.tpv_view_lifter import TpvViewLifter
from holo_plane_jepa.visualization.tpv_diagnostics_visualizer import TpvDiagnosticsVisualizer


def test_tpv_diagnostics_visuals_and_metrics() -> None:
    """All TpvDiagnosticsVisualizer panels and scalar metrics produce valid shapes and values."""
    shapes = {"hw": (4, 4), "dh": (2, 4), "wd": (4, 2)}
    planes = {
        "hw": torch.randn(3, 16, 12),
        "dh": torch.randn(3, 8, 12),
        "wd": torch.randn(3, 8, 12),
    }

    pca_panel = TpvDiagnosticsVisualizer.build_joint_vs_per_plane_pca(planes, shapes, tile_size=32)
    assert pca_panel.shape == (3, 64, 96)

    norm_cos_panel = TpvDiagnosticsVisualizer.build_l2_norm_and_query_cos_panel(planes, shapes, tile_size=32)
    assert norm_cos_panel.shape == (3, 64, 96)

    kmeans_panel = TpvDiagnosticsVisualizer.build_kmeans_panel(planes, shapes, tile_size=32)
    assert kmeans_panel.shape == (3, 32, 96)

    vol_panel = TpvDiagnosticsVisualizer.build_volumetric_z_slices_panel(planes, shapes, tile_size=32)
    assert vol_panel.shape == (3, 32, 128)

    svd_panel = TpvDiagnosticsVisualizer.build_svd_spectrum_panel(planes, tile_size=32)
    assert svd_panel.shape == (3, 32, 96)

    metrics = TpvDiagnosticsVisualizer.compute_tpv_diagnostics(planes, shapes)
    assert abs(metrics["diag/norm_share_hw"] + metrics["diag/norm_share_dh"] + metrics["diag/norm_share_wd"] - 1.0) < 1e-5
    assert "diag/height_var_ratio_dh" in metrics
    assert "diag/rankme_hw" in metrics
    assert "diag/batch_to_spatial_hw" in metrics


def test_tpv_batch_sim_ica_and_cvha_panels() -> None:
    """Batch similarity matrix, ICA ref points, and CVHA cross-plane affinity render cleanly."""
    shapes = {"hw": (4, 4), "dh": (2, 4), "wd": (4, 2)}
    planes = {"hw": torch.randn(2, 16, 12), "dh": torch.randn(2, 8, 12), "wd": torch.randn(2, 8, 12)}
    preds = {"hw": torch.randn(2, 4, 8, 12), "dh": torch.randn(2, 4, 4, 12), "wd": torch.randn(2, 4, 4, 12)}
    tgts = {"hw": torch.randn(2, 8, 12), "dh": torch.randn(2, 4, 12), "wd": torch.randn(2, 4, 12)}
    idx = {
        "hw": torch.arange(8).unsqueeze(0).expand(2, -1),
        "dh": torch.arange(4).unsqueeze(0).expand(2, -1),
        "wd": torch.arange(4).unsqueeze(0).expand(2, -1),
    }

    sim_panel, sim_metrics = TpvDiagnosticsVisualizer.build_batch_similarity_and_cos_err(
        preds, tgts, idx, shapes, tile_size=32
    )
    assert sim_panel.shape == (3, 64, 96)
    assert "diag/eval_top1_hw" in sim_metrics

    lifter = TpvViewLifter(num_cams=3, tpv_h=4, tpv_w=4, tpv_z=2, embed_dim=12, num_heads=4, depth=1)
    imgs = torch.rand(2, 3, 3, 32, 32)
    ica_panel = TpvDiagnosticsVisualizer.build_ica_ref_points_panel(imgs, lifter, planes, tile_size=32)
    assert ica_panel.shape == (3, 32, 96)

    self_attn = torch.softmax(torch.randn(2, 4, 32, 32), dim=-1)
    cvha_panel = TpvDiagnosticsVisualizer.build_cvha_cross_plane_affinity(self_attn, planes, shapes, tile_size=32)
    assert cvha_panel.shape == (3, 32, 96)
