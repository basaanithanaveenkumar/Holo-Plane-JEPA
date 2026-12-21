"""Abstract base class for registered visualization renderers."""

from abc import ABC, abstractmethod
from typing import Any

import torch


class BaseVisualizer(ABC):
    """Contract for tensor image renderers registered in ``VISUALIZERS``."""

    @abstractmethod
    def render(self, *args: Any, **kwargs: Any) -> torch.Tensor | dict[str, torch.Tensor]:
        """Render one or more ``(3, H, W)`` float tensors in ``[0, 1]``."""
