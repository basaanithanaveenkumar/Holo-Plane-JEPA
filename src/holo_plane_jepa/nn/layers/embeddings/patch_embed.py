"""2D image-to-patch token embedding layer."""

import torch
from torch import nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class PatchEmbed(nn.Module):
    """Splits a 2D image tensor into non-overlapping patches and projects each to embed_dim."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 96,
    ) -> None:
        super().__init__()
        if img_size <= 0 or patch_size <= 0:
            raise ValueError("img_size and patch_size must be positive integers.")
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project BCHW images into BND patch embeddings."""
        _b, _c, h, w = x.shape  # (B, C, H, W)
        if h != self.img_size or w != self.img_size:
            raise ValueError(
                f"Expected spatial size ({self.img_size}, {self.img_size}), got ({h}, {w})."
            )
        x = self.proj(x)  # (B, D, H_p, W_p)
        x = x.flatten(2)  # (B, D, N) where N = H_p * W_p
        x = x.transpose(1, 2)  # (B, N, D)
        return x  # (B, N, D)
