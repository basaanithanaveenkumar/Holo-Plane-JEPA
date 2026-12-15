import pytest
import torch

from holo_plane_jepa.nn.learned_gaussian_noise import LearnedGaussianNoise
from holo_plane_jepa.nn.mode_diversity_loss import ModeDiversityLoss
from holo_plane_jepa.nn.noise_best_k_router import NoiseBestKRouter
from holo_plane_jepa.nn.router_cross_plane_predictor import RouterCrossPlanePredictor


def test_noise_best_k_router_outputs_valid_probabilities_and_noise() -> None:
    """NoiseBestKRouter produces normalized probabilities summing to 1."""
    router = NoiseBestKRouter(in_dim=96, num_modes=4, top_k=4)
    x = torch.randn(3, 18, 96)

    router.train()
    out_train = router(x)
    assert out_train["probs"].shape == (3, 4)
    assert torch.allclose(out_train["probs"].sum(dim=-1), torch.ones(3), atol=1e-5)
    assert (out_train["noise_std"] > 0.0).all()

    router.eval()
    out_a = router(x)
    out_b = router(x)
    assert torch.allclose(out_a["probs"], out_b["probs"])


def test_noise_best_k_router_top_k_sparsifies_probabilities() -> None:
    """When top_k < num_modes, non-selected modes receive zero probability."""
    router = NoiseBestKRouter(in_dim=64, num_modes=4, top_k=2)
    router.eval()
    probs = router(torch.randn(2, 10, 64))["probs"]
    assert (probs > 0.0).sum(dim=-1).tolist() == [2, 2]


def test_learned_gaussian_noise_perturbs_only_when_enabled_in_train() -> None:
    """LearnedGaussianNoise perturbs in train() when enabled and is identity otherwise."""
    noise_layer = LearnedGaussianNoise(embed_dim=64, enabled=True, min_std=0.05)
    x = torch.zeros(2, 8, 64)

    noise_layer.train()
    x_noisy, mean_std = noise_layer(x)
    assert x_noisy.shape == x.shape
    assert not torch.allclose(x_noisy, x)
    assert mean_std.item() >= 0.05

    noise_layer.eval()
    x_eval, _ = noise_layer(x)
    assert torch.allclose(x_eval, x)


def test_router_cross_plane_predictor_returns_raw_candidate_modes() -> None:
    """RouterCrossPlanePredictor returns raw (B, M, N_tgt, D) candidate modes without blending."""
    pred = RouterCrossPlanePredictor(
        num_modes=4,
        top_k=4,
        max_tokens_per_plane=24,
        context_dim=96,
        predictor_dim=64,
        depth=1,
        num_heads=4,
    )
    ctx = torch.randn(2, 16, 96)
    ctx_planes = torch.zeros(2, 16, dtype=torch.long)
    ctx_pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    tgt_pos = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.long)

    candidates = pred(ctx, ctx_planes, ctx_pos, target_plane_id=1, target_pos_ids=tgt_pos)
    assert candidates.shape == (2, 4, 3, 96)

    details = pred(
        ctx,
        ctx_planes,
        ctx_pos,
        target_plane_id=1,
        target_pos_ids=tgt_pos,
        return_details=True,
    )
    assert details["mode_preds"].shape == (2, 4, 3, 96)
    assert details["router_probs"].shape == (2, 4)
    assert "pred_latents" not in details

    with pytest.raises(ValueError, match="num_modes"):
        NoiseBestKRouter(in_dim=64, num_modes=0)


def test_noise_best_k_router_load_balancing_bias_wakes_dead_modes() -> None:
    """Load-balancing bias boosts underused modes when ema_usage is skewed."""
    router = NoiseBestKRouter(
        in_dim=32,
        num_modes=4,
        top_k=4,
        balance_bias_strength=4.0,
        exploration_noise_scale=0.5,
        exploration_steps=10,
    )
    # Zero out gate weights so bias alone governs clean logits.
    with torch.no_grad():
        router.gate_linear.weight.zero_()
        router.gate_linear.bias.zero_()
        router.ema_usage.copy_(torch.tensor([0.97, 0.01, 0.01, 0.01]))

    router.train()
    out = router(torch.randn(8, 6, 32))
    # Underused modes (1, 2, 3) should receive higher probability than monopolizing mode 0.
    assert out["probs"][:, 1:].mean() > out["probs"][:, 0].mean()
    assert out["balance_loss"].item() >= 0.9
    assert 0.0 <= out["entropy"].item() <= 1.01


def test_noise_best_k_router_infomax_and_scale_invariance() -> None:
    """Router normalizes tiny pooled embeddings and penalizes 1/M batch collapse via infomax_loss."""
    torch.manual_seed(0)
    router = NoiseBestKRouter(in_dim=32, num_modes=4, top_k=2)
    router.eval()

    x = torch.randn(6, 8, 32)
    out_full = router(x)
    out_scaled = router(x * 0.01)
    assert torch.allclose(out_full["probs"], out_scaled["probs"], atol=1e-5)
    assert "infomax_loss" in out_full

    # Collapsed gate (always picks mode 0) should have higher infomax_loss than diverse routing.
    with torch.no_grad():
        router.gate_linear.weight.zero_()
        router.gate_linear.bias.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
    out_collapsed = router(x)
    assert out_collapsed["infomax_loss"].item() > 0.9


def test_mode_diversity_loss_penalizes_clones_and_vanishes_on_orthogonal() -> None:
    """ModeDiversityLoss returns ~1.0 for cloned modes and ~0.0 for orthogonal modes."""
    criterion = ModeDiversityLoss()

    base = torch.randn(4, 1, 6, 16)
    clones = base.expand(4, 4, 6, 16).clone().requires_grad_(True)
    loss_clone = criterion(clones)
    assert loss_clone.item() > 0.9
    loss_clone.backward()
    assert clones.grad is not None and torch.isfinite(clones.grad).all()

    # Orthogonal modes: construct 4 mutually orthogonal unit vectors in dim 16.
    eye_modes = torch.eye(4, 16).view(1, 4, 1, 16).expand(4, 4, 6, 16).clone()
    loss_ortho = criterion(eye_modes)
    assert loss_ortho.item() < 1e-5

    with pytest.raises(ValueError, match="num_modes"):
        criterion(torch.randn(2, 1, 4, 8))
