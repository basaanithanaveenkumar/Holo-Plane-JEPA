"""Abstract base class for registered datasets."""

from abc import ABC, abstractmethod
from typing import Any

from torch.utils.data import Dataset


class BaseDataset(Dataset[dict[str, Any]], ABC):
    """Contract for map-style datasets registered in ``DATASETS``."""

    @abstractmethod
    def __len__(self) -> int:
        """Return number of samples in the dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one sample dictionary."""
