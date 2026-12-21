"""Unit tests for RepresentationVisualizer PCA panels and TensorBoard visual logging."""

from pathlib import Path

import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator
from holo_plane_jepa.visualization.attention_visualizer import AttentionVisualizer
from holo_plane_jepa.visualization.pca_visualizer import PcaVisualizer
from holo_plane_jepa.logging_utils.tensorboard_logger import TensorBoardExperimentLogger


def test_original_vs_lifted_panel_shape_and_range() -> None:
    """build_original_vs_lifted_panel produces a valid (3, 2*tile, 3*tile) RGB image in [0, 1]."""
    images = torch.rand(2, 3, 3, 32, 32)
    lifted = {
        "hw": torch.randn(2, 24, 16),
        "dh": torch.randn(2, 18, 16),
        "wd": torch.randn(2, 12, 16),
    }
    shapes = {"hw": (6, 4), "dh": (3, 6), "wd": (4, 3)}
    panel = PcaVisualizer.build_original_vs_lifted_panel(images, lifted, shapes, tile_size=48)
    assert panel.shape == (3, 100, 152)
    assert float(panel.min()) >= 0.0
    assert float(panel.max()) <= 1.0


def test_target_vs_predicted_panel_handles_multimode_and_metrics() -> None:
    """build_target_vs_predicted_panel and compute_representation_metrics handle 4D mode_preds."""
    shapes = {"hw": (4, 4), "dh": (2, 4), "wd": (4, 2)}
    lifted = {"hw": torch.randn(2, 16, 12), "dh": torch.randn(2, 8, 12), "wd": torch.randn(2, 8, 12)}
    preds = {"hw": torch.randn(2, 4, 8, 12), "dh": torch.randn(2, 4, 4, 12), "wd": torch.randn(2, 4, 4, 12)}
    tgts = {"hw": torch.randn(2, 8, 12), "dh": torch.randn(2, 4, 12), "wd": torch.randn(2, 4, 12)}
    idx = {
        "hw": torch.tensor([[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]]),
        "dh": torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]]),
        "wd": torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]]),
    }

    imgs = torch.rand(2, 3, 3, 32, 32)
    panel = PcaVisualizer.build_target_vs_predicted_panel(imgs, tgts, preds, idx, shapes, tile_size=32)
    assert panel.shape == (3, 140, 104)
    assert float(panel.min()) >= 0.0 and float(panel.max()) <= 1.0

    metrics = PcaVisualizer.compute_representation_metrics(lifted, preds, tgts)
    for plane in ("hw", "dh", "wd"):
        assert f"repr/lifted_eff_rank_{plane}" in metrics
        assert f"repr/pred_tgt_cos_{plane}" in metrics
        assert -1.01 <= metrics[f"repr/pred_tgt_cos_{plane}"] <= 1.01


def test_tensorboard_logger_writes_images_embeddings_and_config(tmp_path: Path) -> None:
    """TensorBoardExperimentLogger writes images, embeddings, config, and evaluator smoke run."""
    tb = TensorBoardExperimentLogger(tmp_path / "tb_unit")
    tb.log_config({"seed": 42, "model": {"type": "TriPlaneJepaModel"}}, step=0)
    tb.log_image("test/panel", torch.rand(3, 32, 48), step=1)
    tb.log_embeddings("test/emb", torch.randn(12, 8), metadata=["a"] * 6 + ["b"] * 6, step=1)
    tb.close()

    event_files = list((tmp_path / "tb_unit").glob("events.out.tfevents.*"))
    assert len(event_files) >= 1

    cfg = ConfigLoader().load("configs/experiments/tpv_jepa_wta_long_probe.yaml")
    cfg["dataset"]["num_samples"] = 8
    cfg["eval"]["val_samples"] = 4
    cfg["eval"]["batch_size"] = 4
    cfg["eval"]["jepa_steps"] = 2
    cfg["eval"]["probe_steps"] = 2
    cfg["eval"]["tensorboard"] = {
        "enabled": True,
        "log_dir": str(tmp_path / "tb_smoke"),
        "param_log_every": 1,
        "visual_log_every": 1,
    }
    report = PlaneCollapseEvaluator().run(cfg)
    assert len(report["jepa_losses"]) == 2
    assert list((tmp_path / "tb_smoke").glob("events.out.tfevents.*"))


def test_attention_map_panels_and_cli_parse() -> None:
    """DINO image, TPV plane, and predictor attention panels render valid RGB tensors."""
    from holo_plane_jepa.cli.train import parse_args

    args = parse_args(["--config", "configs/smoke/tpv_jepa_smoke.yaml", "--steps", "5"])
    assert args.config == "configs/smoke/tpv_jepa_smoke.yaml"
    assert args.steps == 5

    imgs = torch.rand(2, 3, 3, 32, 32)
    vit_attn = torch.softmax(torch.randn(6, 4, 16, 16), dim=-1)
    vit_overlay = AttentionVisualizer.build_vit_attention_overlay_panel(imgs, vit_attn, tile_size=32)
    assert vit_overlay.shape == (3, 104, 212)
    assert float(vit_overlay.min()) >= 0.0 and float(vit_overlay.max()) <= 1.0

    raw_heads = AttentionVisualizer.build_vit_attention_heads_raw_panel(imgs, vit_attn, tile_size=32)
    assert raw_heads.shape == (3, 104, 176)

    shapes = {"hw": (4, 4), "dh": (2, 4), "wd": (4, 2)}
    tpv_self = torch.softmax(torch.randn(2, 4, 32, 32), dim=-1)
    tpv_cross = torch.softmax(torch.randn(2, 4, 32, 48), dim=-1)
    tpv_panel = AttentionVisualizer.build_tpv_plane_attention_panel(imgs, tpv_self, tpv_cross, shapes, tile_size=32)
    assert tpv_panel.shape == (3, 104, 104)

    pred_attns = {
        "hw": torch.softmax(torch.randn(2, 4, 20, 20), dim=-1),
        "dh": torch.softmax(torch.randn(2, 4, 16, 16), dim=-1),
        "wd": torch.softmax(torch.randn(2, 4, 16, 16), dim=-1),
    }
    tgt_idx = {
        "hw": torch.arange(8).unsqueeze(0).expand(2, -1),
        "dh": torch.arange(4).unsqueeze(0).expand(2, -1),
        "wd": torch.arange(4).unsqueeze(0).expand(2, -1),
    }
    pred_panel = AttentionVisualizer.build_predictor_attention_panel(imgs, pred_attns, tgt_idx, shapes, tile_size=32)
    assert pred_panel.shape == (3, 104, 104)

