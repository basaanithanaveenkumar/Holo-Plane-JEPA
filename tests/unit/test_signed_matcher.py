import pytest
import torch

from holo_plane_jepa.losses.objectives.differentiable_signed_matcher import DifferentiableSignedMatcher
from holo_plane_jepa.losses.regularizers.sigreg_loss import SigRegLoss


def test_signed_matcher_outputs_ternary_w_and_gradients() -> None:
    """DifferentiableSignedMatcher produces {-1, 0, +1} W in train and differentiable grads."""
    matcher = DifferentiableSignedMatcher(emb_dim=32, hidden_dim=64)
    e_pred = torch.randn(2, 4, 6, 32, requires_grad=True)
    p_logits = torch.randn(2, 4, requires_grad=True)
    p_pred = torch.softmax(p_logits, dim=-1)
    p_pred.retain_grad()
    e_targ = torch.randn(2, 4, 6, 32)
    p_targ = torch.softmax(torch.randn(2, 4), dim=-1)

    matcher.train()
    out = matcher(e_pred, p_pred, e_targ, p_targ, tau=1.0)
    w = out["w"]
    assert w.shape == (2, 4, 4)
    unique_vals = set(w.detach().unique().tolist())
    assert unique_vals.issubset({-1.0, 0.0, 1.0})
    assert torch.isfinite(out["loss"])

    out["loss"].backward()
    assert e_pred.grad is not None
    assert torch.isfinite(e_pred.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in matcher.parameters())


def test_signed_matcher_alone_addition_and_subtraction_math() -> None:
    """Verify exact embedding arithmetic for alone (+1), addition (+1,+1), and subtraction (+1,-1)."""
    e_pred = torch.tensor(
        [[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]]
    )  # (B=1, K=3, N=1, D=2)
    p_pred = torch.tensor([[0.32, 0.38, 0.30]])
    w = torch.tensor(
        [
            [
                [1.0, 1.0, 0.0],   # addition: e0 + e1, p0 + p1 = 0.70
                [0.0, 1.0, -1.0],  # subtraction: e1 - e2, p1 - p2 = 0.08
                [1.0, 0.0, 0.0],   # alone: e0, p0 = 0.32
            ]
        ]
    )
    e_comb = torch.einsum("bmk,bknd->bmnd", w, e_pred)
    p_comb = torch.bmm(w, p_pred.unsqueeze(-1)).squeeze(-1)

    assert torch.allclose(e_comb[0, 0, 0], torch.tensor([4.0, 6.0]))
    assert torch.allclose(e_comb[0, 1, 0], torch.tensor([-2.0, -2.0]))
    assert torch.allclose(e_comb[0, 2, 0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(p_comb[0], torch.tensor([0.70, 0.08, 0.32]), atol=1e-5)


def test_sigreg_loss_penalizes_constant_collapse() -> None:
    """SigRegLoss penalizes collapsed batch tensors higher than isotropic Gaussian."""
    sigreg = SigRegLoss(num_slices=64, num_knots=17)
    collapsed = torch.randn(1, 12, 32).expand(16, -1, -1).clone()
    isotropic = torch.randn(64, 12, 32)
    assert sigreg(collapsed) > sigreg(isotropic)
