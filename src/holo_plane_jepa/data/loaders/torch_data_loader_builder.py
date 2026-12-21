"""Config-driven PyTorch DataLoader builder registered in ``LOADERS``."""

from typing import Any

from torch.utils.data import DataLoader, Dataset

from holo_plane_jepa.core.registries import LOADERS


@LOADERS.register()
class TorchDataLoaderBuilder:
    """Builds a PyTorch ``DataLoader`` from validated configuration parameters."""

    def __init__(
        self,
        batch_size: int = 16,
        shuffle: bool = True,
        num_workers: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}.")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.drop_last = drop_last

    def build(self, dataset: Dataset[Any]) -> DataLoader[Any]:
        """Construct and return a configured ``DataLoader`` wrapping ``dataset``."""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
        )
