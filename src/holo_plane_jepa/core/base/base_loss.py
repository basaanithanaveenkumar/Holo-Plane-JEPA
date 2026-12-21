"""Abstract base class for registered loss modules."""

from abc import ABC, abstractmethod
from typing import Any

from torch import nn


class BaseLoss(nn.Module, ABC):
    """Contract for every loss component registered in ``LOSSES``."""

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute scalar loss or structured dictionary containing ``'loss'``."""
