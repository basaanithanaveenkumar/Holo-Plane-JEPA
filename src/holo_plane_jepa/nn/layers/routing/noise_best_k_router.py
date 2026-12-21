"""Multi-mode noisy router with brief exploration noise and load-balancing bias (Post-007 baseline)."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class NoiseBestKRouter(nn.Module):
    """Routes context tokens across ``num_modes`` predictors with noise and load balancing."""

    ema_usage: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        num_modes: int = 4,
        top_k: int = 4,
        noise_eps: float = 1e-6,
        balance_bias_strength: float = 0.0,
        exploration_noise_scale: float = 0.0,
        exploration_steps: int = 0,
        usage_ema_decay: float = 0.9,
    ) -> None:
        super().__init__()
        if num_modes <= 0:
            raise ValueError(f"num_modes must be positive, got {num_modes}.")
        if not 1 <= top_k <= num_modes:
            raise ValueError(f"top_k ({top_k}) must be in [1, num_modes={num_modes}].")

        self.num_modes = num_modes
        self.top_k = top_k
        self.noise_eps = noise_eps
        self.balance_bias_strength = balance_bias_strength
        self.exploration_noise_scale = exploration_noise_scale
        self.exploration_steps = exploration_steps
        self.usage_ema_decay = usage_ema_decay

        self.gate_linear = nn.Linear(in_dim, num_modes)
        self.noise_linear = nn.Linear(in_dim, num_modes)

        self.register_buffer("ema_usage", torch.full((num_modes,), 1.0 / num_modes))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long))

    def _exploration_std(self) -> float:
        """Compute linearly decaying exploration noise scale for early training steps."""
        if self.exploration_steps <= 0 or self.exploration_noise_scale <= 0.0:
            return 0.0
        step = int(self.step_count.item())
        if step >= self.exploration_steps:
            return 0.0
        decay = 1.0 - (float(step) / float(self.exploration_steps))
        return self.exploration_noise_scale * decay

    def forward(self, context_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute mode probabilities ``(B, M)`` and load-balancing diagnostics."""
        # 1. Pool cross-plane context tokens into a scene-level routing vector.
        pooled = context_tokens.mean(dim=1)  # (B, D)

        # 2. Compute clean logits and learned input-dependent Gaussian noise scale.
        clean_logits = self.gate_linear(pooled)  # (B, M)
        noise_std = F.softplus(self.noise_linear(pooled)) + self.noise_eps  # (B, M)

        # 3. During training, apply load-balancing bias + learned & exploration noise.
        if self.training:
            target_usage = 1.0 / float(self.num_modes)
            load_bias = self.balance_bias_strength * (target_usage - self.ema_usage)  # (M,)
            explore_std = self._exploration_std()
            total_std = noise_std + explore_std  # (B, M)
            noise = torch.randn_like(clean_logits) * total_std  # (B, M)
            logits = clean_logits + load_bias.unsqueeze(0) + noise  # (B, M)
        else:
            logits = clean_logits  # (B, M)

        # 4. Optionally sparsify to top-k modes, then normalize into probabilities.
        if self.top_k < self.num_modes:
            top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)  # (B, K), (B, K)
            sparse_logits = torch.full_like(logits, float("-inf"))  # (B, M)
            sparse_logits.scatter_(dim=-1, index=top_idx, src=top_vals)  # (B, M)
            probs = torch.softmax(sparse_logits, dim=-1)  # (B, M)
        else:
            probs = torch.softmax(logits, dim=-1)  # (B, M)

        # 5. Compute Switch-style load-balancing loss, normalized entropy, and active modes.
        mean_probs = probs.mean(dim=0)  # (M,)
        winners = probs.argmax(dim=-1)  # (B,)
        frac = F.one_hot(winners, num_classes=self.num_modes).float().mean(dim=0)  # (M,)
        balance_loss = float(self.num_modes) * (frac * mean_probs).sum()  # scalar ()

        denom = math.log(max(2, self.num_modes))
        entropy = -(mean_probs * torch.log(mean_probs + 1e-8)).sum() / denom  # scalar ()
        active_modes = (mean_probs > (0.25 / float(self.num_modes))).sum()  # scalar ()

        if self.training:
            with torch.no_grad():
                self.ema_usage.mul_(self.usage_ema_decay).add_(
                    mean_probs.detach(),
                    alpha=1.0 - self.usage_ema_decay,
                )
                self.step_count.add_(1)

        return {
            "probs": probs,
            "logits": logits,
            "noise_std": noise_std,
            "balance_loss": balance_loss,
            "infomax_loss": torch.zeros((), device=probs.device),
            "entropy": entropy,
            "active_modes": active_modes,
        }
