"""Step throughput and system memory performance metric for Section 9.7 logging."""

import torch

from holo_plane_jepa.core.base.base_metric import BaseMetric
from holo_plane_jepa.core.registries import METRICS


@METRICS.register()
class ThroughputMetric(BaseMetric):
    """Computes samples/sec throughput, step latency, and GPU memory usage in MB."""

    def compute(self, num_samples: int, elapsed_seconds: float) -> dict[str, float]:
        """Return Section 9.7 performance and system scalar metrics."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        if elapsed_seconds <= 0.0:
            raise ValueError(f"elapsed_seconds must be positive, got {elapsed_seconds}.")

        gpu_mb = (
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "performance/samples_per_second": float(num_samples) / elapsed_seconds,
            "performance/step_seconds": float(elapsed_seconds),
            "system/gpu_memory": gpu_mb,
        }
