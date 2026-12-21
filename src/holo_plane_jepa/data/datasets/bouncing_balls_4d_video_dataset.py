"""Synthetic 4D multi-camera bouncing-balls video dataset for Video Holo-JEPA."""

import torch

from holo_plane_jepa.core.base.base_dataset import BaseDataset
from holo_plane_jepa.core.registries import DATASETS
from holo_plane_jepa.data.datasets.bouncing_balls_3d_dataset import (
    BouncingBalls3DDataset,
)


@DATASETS.register()
class BouncingBalls4DVideoDataset(BaseDataset):
    """Generates 3-camera 3D bouncing-ball video clips ``(N, T, 3, 3, H, W)``."""

    def __init__(
        self,
        num_samples: int = 32,
        num_frames: int = 4,
        num_objects: int = 2,
        img_size: int = 32,
        box_half_extent: float = 0.55,
        speed: float = 0.12,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if num_samples <= 0 or num_frames < 2 or img_size <= 0:
            raise ValueError("num_samples > 0, num_frames >= 2, and img_size > 0 are required.")

        self.num_samples = num_samples
        self.num_frames = num_frames
        self.img_size = img_size

        gen = torch.Generator().manual_seed(seed)
        pos = (torch.rand((num_samples, num_objects, 3), generator=gen) * 2.0 - 1.0) * (box_half_extent * 0.7)
        vel = (torch.rand((num_samples, num_objects, 3), generator=gen) * 2.0 - 1.0) * speed
        radii = 0.18 + 0.04 * torch.rand((num_samples, num_objects), generator=gen)

        helper = BouncingBalls3DDataset(
            num_samples=1,
            num_objects=num_objects,
            img_size=img_size,
            box_half_extent=box_half_extent,
            seed=seed,
        )

        clips: list[torch.Tensor] = []
        coords_seq: list[torch.Tensor] = []
        limit = box_half_extent - 0.18
        for _ in range(num_frames):
            clips.append(helper._render_batch(pos, radii))  # (N, 3, 3, H, W)
            coords_seq.append(pos.clone())
            pos = pos + vel
            over = pos.abs() > limit
            vel = torch.where(over, -vel, vel)
            pos = torch.clamp(pos, -limit, limit)

        self.videos = torch.stack(clips, dim=1)  # (N, T, 3, 3, H, W)
        self.coords = torch.stack(coords_seq, dim=1)  # (N, T, K, 3)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "videos": self.videos[index],
            "coords": self.coords[index],
        }
