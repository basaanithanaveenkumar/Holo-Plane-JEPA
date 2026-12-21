"""TensorBoard scalar, text, image, embedding, hparams, and parameter histogram logger.

Rank-0 guarded and resume-aware (`purge_step`) per Section 9.7.
"""

from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch
import yaml
from loguru import logger
from torch import nn
from torch.utils.tensorboard import SummaryWriter


class TensorBoardExperimentLogger:
    """Logs metrics, visuals, configs, hparams, and parameters to TensorBoard on rank 0."""

    def __init__(
        self,
        log_dir: str | Path,
        rank: int = 0,
        purge_step: int | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.rank = rank
        self.is_primary = rank == 0
        self.writer: SummaryWriter | None = None
        if self.is_primary:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(self.log_dir), purge_step=purge_step)
            logger.info("Initialized TensorBoardExperimentLogger at {}", self.log_dir)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def log_scalars(self, step: int, metrics: dict[str, float]) -> None:
        """Write scalar metrics to TensorBoard under their tag names."""
        if self.writer is None:
            return
        for tag, value in metrics.items():
            self.writer.add_scalar(tag, float(value), global_step=step)

    def log_text(self, tag: str, text_string: str, step: int = 0) -> None:
        """Write a markdown/text artifact to TensorBoard."""
        if self.writer is None:
            return
        self.writer.add_text(tag, text_string, global_step=step)

    def log_config(self, cfg: dict[str, Any], step: int = 0) -> None:
        """Log the full resolved YAML experiment configuration to TensorBoard."""
        if self.writer is None:
            return
        yaml_str = yaml.safe_dump(cfg, sort_keys=False)
        self.writer.add_text("config/resolved_yaml", f"```yaml\n{yaml_str}\n```", global_step=step)

    def log_hparams(self, hparams: dict[str, Any], metrics: dict[str, float]) -> None:
        """Log final scalar hyperparameters alongside final metrics."""
        if self.writer is None:
            return
        clean_hp = {k: v for k, v in hparams.items() if isinstance(v, (int, float, str, bool))}
        clean_m = {k: float(v) for k, v in metrics.items()}
        self.writer.add_hparams(clean_hp, clean_m)

    def log_image(self, tag: str, image: torch.Tensor, step: int) -> None:
        """Write a ``(3, H, W)`` float image tensor in ``[0, 1]`` to TensorBoard."""
        if self.writer is None:
            return
        img = torch.clamp(image.detach().float().cpu(), 0.0, 1.0)
        self.writer.add_image(tag, img, global_step=step, dataformats="CHW")

    def log_embeddings(
        self,
        tag: str,
        embeddings: torch.Tensor,
        metadata: list[str] | None = None,
        step: int = 0,
    ) -> None:
        """Write ``(N, D)`` embeddings to TensorBoard Projector for interactive PCA/t-SNE."""
        if self.writer is None:
            return
        self.writer.add_embedding(
            embeddings.detach().float().cpu(),
            metadata=metadata,
            tag=tag,
            global_step=step,
        )

    @torch.no_grad()
    def log_all_parameters(
        self,
        step: int,
        model: nn.Module,
        include_histograms: bool = True,
    ) -> list[str]:
        """Log norm, std, and optional weight/grad histograms for every named parameter."""
        if self.writer is None:
            return []
        logged: list[str] = []
        for name, param in model.named_parameters():
            clean_name = name.replace(".", "/")
            data = param.detach().float()
            self.writer.add_scalar(f"param_norm/{clean_name}", float(data.norm().item()), step)
            std_val = float(data.std(unbiased=False).item()) if data.numel() > 1 else 0.0
            self.writer.add_scalar(f"param_std/{clean_name}", std_val, step)
            if include_histograms:
                self.writer.add_histogram(f"params/{clean_name}", data.cpu(), step)

            if param.grad is not None:
                grad = param.grad.detach().float()
                self.writer.add_scalar(f"grad_norm/{clean_name}", float(grad.norm().item()), step)
                if include_histograms:
                    self.writer.add_histogram(f"grads/{clean_name}", grad.cpu(), step)
            logged.append(name)
        return logged

    def flush(self) -> None:
        """Flush buffered TensorBoard events to disk."""
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        """Flush and close the underlying SummaryWriter safely."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None
