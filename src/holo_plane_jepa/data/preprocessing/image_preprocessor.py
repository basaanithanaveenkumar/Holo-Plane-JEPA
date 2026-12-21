"""Image tensor preprocessor normalizing PIL, NumPy, or Tensor inputs to resized CHW floats."""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_processor import BaseProcessor
from holo_plane_jepa.core.registries import PROCESSORS


@PROCESSORS.register()
class ImagePreprocessor(BaseProcessor):
    """Converts raw RGB/grayscale images into resized ``(3, img_size, img_size)`` tensors in ``[0, 1]``."""

    def __init__(self, img_size: int = 64) -> None:
        if img_size <= 0:
            raise ValueError(f"img_size must be positive, got {img_size}.")
        self.img_size = img_size

    def process(self, sample: Any) -> Tensor:
        """Convert PIL Image, NumPy array, or Torch tensor into ``(3, H, W)`` float in ``[0, 1]``."""
        if torch.is_tensor(sample):
            tensor = sample.detach().float()
            if (
                tensor.ndim == 3
                and tensor.shape[-1] in (1, 3, 4)
                and tensor.shape[0] not in (1, 3, 4)
            ):
                tensor = tensor.permute(2, 0, 1)  # (C, H, W)
        else:
            arr = np.asarray(sample)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)  # (H, W, 3)
            tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float()  # (C, H, W)

        if tensor.ndim != 3:
            raise ValueError(f"Expected 3D image tensor (C, H, W), got shape {tuple(tensor.shape)}.")
        if tensor.shape[0] == 1:
            tensor = tensor.expand(3, -1, -1)  # (3, H, W)
        elif tensor.shape[0] > 3:
            tensor = tensor[:3]  # (3, H, W)

        if float(tensor.max().item()) > 1.0:
            tensor = tensor / 255.0
        tensor = torch.clamp(tensor, 0.0, 1.0)

        if tensor.shape[1] != self.img_size or tensor.shape[2] != self.img_size:
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)  # (3, img_size, img_size)
        return tensor
