import sys
from pathlib import Path
import torch

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.builder import build_from_cfg
from holo_plane_jepa.core.registries import MODELS


def test_jepa_end_to_end_from_yaml_config() -> None:
    """Config -> Registry -> JepaModel forward, backward, and EMA update work end-to-end."""
    # Ensure model and nn modules are imported so registries are populated.
    import holo_plane_jepa.losses  # noqa: F401
    import holo_plane_jepa.nn.models  # noqa: F401
    import holo_plane_jepa.nn  # noqa: F401

    repo_root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader().load(repo_root / "configs" / "experiments" / "jepa_smoke_test.yaml")

    model = build_from_cfg(cfg["model"], MODELS)
    images = torch.randn(2, 3, 64, 64)

    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=cfg["experiment"]["learning_rate"],
    )
    optimizer.zero_grad()

    outputs = model(images)
    loss = outputs["loss"]
    pred_latents = outputs["pred_latents"]
    target_latents = outputs["target_latents"]

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert pred_latents.shape == target_latents.shape
    assert pred_latents.shape[0] == 2
    assert pred_latents.shape[2] == cfg["model"]["backbone"]["embed_dim"]

    loss.backward()

    ctx_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.context_encoder.parameters()
    )
    pred_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.predictor.parameters()
    )
    tgt_requires_grad = any(p.requires_grad for p in model.target_encoder.parameters())

    assert ctx_has_grad
    assert pred_has_grad
    assert not tgt_requires_grad

    # Step optimizer so context weights diverge from initial target weights, then EMA update.
    optimizer.step()
    before_tgt = next(model.target_encoder.parameters()).detach().clone()
    model.update_target_encoder(momentum=0.5)
    after_tgt = next(model.target_encoder.parameters()).detach()
    assert not torch.allclose(before_tgt, after_tgt)


def test_nn_layer_boundary_does_not_import_models() -> None:
    """Verify nn modules stay decoupled from models, training, and datasets."""
    for mod_name in list(sys.modules):
        if mod_name.startswith("holo_plane_jepa.nn"):
            mod = sys.modules[mod_name]
            mod_file = getattr(mod, "__file__", "") or ""
            if mod_file:
                text = Path(mod_file).read_text(encoding="utf-8")
                assert "holo_plane_jepa.models" not in text
                assert "holo_plane_jepa.training" not in text
                assert "holo_plane_jepa.datasets" not in text
