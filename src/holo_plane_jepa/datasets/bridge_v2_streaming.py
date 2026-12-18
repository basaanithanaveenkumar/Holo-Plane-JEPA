"""Hugging Face streaming BridgeData V2 multi-camera robotics dataset."""

from collections.abc import Iterable
from typing import Any

from holo_plane_jepa.datasets.base_hf_robotics_stream import BaseHfRoboticsStreamingDataset
from holo_plane_jepa.registries.instances import DATASETS


@DATASETS.register_module()
class BridgeV2StreamingDataset(BaseHfRoboticsStreamingDataset):
    """Streams multi-camera tabletop manipulation episodes from BridgeData V2 on Hugging Face."""

    def __init__(
        self,
        repo_id: str = "lerobot/bridge_v2",
        split: str = "train",
        camera_keys: tuple[str, ...] = (
            "observation.images.image_0",
            "observation.images.image_1",
            "observation.images.image_2",
        ),
        state_key: str = "observation.state",
        num_samples: int = 128,
        img_size: int = 64,
        seed: int = 42,
        shuffle_buffer: int = 256,
        sample_iterable: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            repo_id=repo_id,
            camera_keys=camera_keys,
            state_key=state_key,
            split=split,
            num_samples=num_samples,
            img_size=img_size,
            seed=seed,
            shuffle_buffer=shuffle_buffer,
            sample_iterable=sample_iterable,
        )
