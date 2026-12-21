"""Base Hugging Face streaming dataset for multi-camera Physical AI robotics trajectories."""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch import Tensor

from holo_plane_jepa.core.base.base_dataset import BaseDataset
from holo_plane_jepa.data.preprocessing.image_preprocessor import ImagePreprocessor


class BaseHfRoboticsStreamingDataset(BaseDataset):
    """Streams multi-camera robotics frames and 3D state coordinates into a fixed buffer."""

    def __init__(
        self,
        repo_id: str,
        camera_keys: tuple[str, ...],
        state_key: str = "observation.state",
        split: str = "train",
        num_samples: int = 128,
        img_size: int = 64,
        seed: int = 42,
        shuffle_buffer: int = 256,
        sample_iterable: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        if num_samples <= 0 or img_size <= 0:
            raise ValueError("num_samples and img_size must be positive integers.")
        if not camera_keys:
            raise ValueError("camera_keys must contain at least one camera key.")

        self.repo_id = repo_id
        self.camera_keys = tuple(camera_keys)
        self.state_key = state_key
        self.split = split
        self.num_samples = num_samples
        self.img_size = img_size
        self.preprocessor = ImagePreprocessor(img_size=img_size)

        stream_iter = self._open_stream(repo_id, split, num_samples, seed, shuffle_buffer, sample_iterable)
        images_list: list[Tensor] = []
        coords_list: list[Tensor] = []
        for row in stream_iter:
            images_list.append(self._extract_cameras(row))  # (3, 3, H, W)
            coords_list.append(self._extract_coord(row))  # (1, 3)
            if len(images_list) >= num_samples:
                break

        if not images_list:
            raise RuntimeError(f"No samples yielded while streaming '{repo_id}' (split={split}).")

        self.images = torch.stack(images_list, dim=0)  # (N, 3, 3, H, W)
        self.coords = torch.stack(coords_list, dim=0)  # (N, 1, 3)
        logger.info(
            "Buffered {} streaming samples from '{}' with shape {}",
            self.images.shape[0],
            repo_id,
            tuple(self.images.shape),
        )

    @staticmethod
    def _open_stream(
        repo_id: str,
        split: str,
        num_samples: int,
        seed: int,
        shuffle_buffer: int,
        sample_iterable: Iterable[dict[str, Any]] | None,
    ) -> Iterable[dict[str, Any]]:
        if sample_iterable is not None:
            return sample_iterable
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Hugging Face 'datasets' is required for streaming robotics datasets. "
                "Install it with: uv pip install datasets"
            ) from exc

        logger.info("Streaming {} samples from HF dataset '{}' (split={})", num_samples, repo_id, split)
        ds = load_dataset(repo_id, split=split, streaming=True)
        if shuffle_buffer > 0:
            ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
        return ds  # type: ignore[no-any-return]

    def _to_chw_tensor(self, raw: Any) -> Tensor:
        """Convert PIL Image, NumPy array, or Torch tensor into resized ``(3, H, W)`` float."""
        return self.preprocessor.process(raw)

    def _extract_cameras(self, row: dict[str, Any]) -> Tensor:
        """Extract 3 camera views from a streamed row, cycling available views if fewer than 3."""
        views = [
            self._to_chw_tensor(row[key])
            for key in self.camera_keys
            if key in row and row[key] is not None
        ]
        if not views:
            raise KeyError(f"None of camera_keys {self.camera_keys} found in streamed sample.")
        while len(views) < 3:
            views.append(views[len(views) % len(views)])
        return torch.stack(views[:3], dim=0)  # (3, 3, H, W)

    def _extract_coord(self, row: dict[str, Any]) -> Tensor:
        """Extract 3D state coordinates ``(1, 3)`` from ``state_key`` (zero-padded if missing)."""
        raw_state = row.get(self.state_key)
        if raw_state is None:
            return torch.zeros((1, 3), dtype=torch.float32)
        state = torch.as_tensor(raw_state, dtype=torch.float32).flatten()
        if state.numel() < 3:
            state = F.pad(state, (0, 3 - state.numel()))
        return state[:3].unsqueeze(0)  # (1, 3)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {"images": self.images[index], "coords": self.coords[index]}
