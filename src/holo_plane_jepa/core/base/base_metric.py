"""Abstract base class for registered metric modules."""

from abc import ABC, abstractmethod
from typing import Any


class BaseMetric(ABC):
    """Contract for every evaluation or diagnostic metric registered in ``METRICS``."""

    @abstractmethod
    def compute(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Compute and return named scalar metric values."""
