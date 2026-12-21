"""Abstract base class for registered data preprocessors."""

from abc import ABC, abstractmethod
from typing import Any


class BaseProcessor(ABC):
    """Contract for preprocessing transforms registered in ``PROCESSORS``."""

    @abstractmethod
    def process(self, sample: Any) -> Any:
        """Transform raw inputs into model-ready tensors."""
