"""Synthetic 3D Bouncing Balls in a Box multi-camera dataset for plane-collapse probing."""

import torch

from holo_plane_jepa.core.base.base_dataset import BaseDataset
from holo_plane_jepa.core.registries import DATASETS


@DATASETS.register()
class BouncingBalls3DDataset(BaseDataset):
    """Generates multi-camera RGB renders of colored 3D spheres with known (x, y, z) labels."""

    DEFAULT_COLORS = (
        (0.95, 0.25, 0.25),  # Sphere 0: coral red
        (0.20, 0.78, 0.95),  # Sphere 1: cyan blue
        (0.95, 0.80, 0.20),  # Sphere 2: gold yellow
    )

    def __init__(
        self,
        num_samples: int = 128,
        num_objects: int = 2,
        img_size: int = 32,
        box_half_extent: float = 0.55,
        min_radius: float = 0.16,
        max_radius: float = 0.24,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not 1 <= num_objects <= 3:
            raise ValueError(f"num_objects must be in [1, 3], got {num_objects}.")
        if num_samples <= 0 or img_size <= 0:
            raise ValueError("num_samples and img_size must be positive integers.")

        self.num_samples = num_samples
        self.num_objects = num_objects
        self.img_size = img_size
        self.colors = torch.tensor(self.DEFAULT_COLORS[:num_objects], dtype=torch.float32)

        gen = torch.Generator().manual_seed(seed)
        self.coords = (
            torch.rand((num_samples, num_objects, 3), generator=gen) * 2.0 - 1.0
        ) * box_half_extent
        self.radii = min_radius + (max_radius - min_radius) * torch.rand(
            (num_samples, num_objects),
            generator=gen,
        )

        # Pre-render all scenes in vectorized batches for fast CPU probing.
        self.images = self._render_batch(self.coords, self.radii)

    @staticmethod
    def _camera_extrinsics() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return calibrated camera origins and orthonormal (right, up, forward) bases."""
        # Cam 0: top-oblique (sees x, y), Cam 1: side (sees y, z), Cam 2: front (sees x, z).
        origins = torch.tensor(
            [
                [0.0, -0.35, 2.35],
                [2.35, 0.0, 0.20],
                [0.0, -2.35, 0.20],
            ],
            dtype=torch.float32,
        )
        ups = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        forwards = torch.nn.functional.normalize(-origins, dim=-1)
        rights = torch.nn.functional.normalize(torch.linalg.cross(forwards, ups, dim=-1), dim=-1)
        cam_ups = torch.nn.functional.normalize(torch.linalg.cross(rights, forwards, dim=-1), dim=-1)
        return origins, rights, cam_ups, forwards

    def _render_batch(self, coords: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        """Render a batch of scenes ``(B, K, 3)`` into ``(B, 3, 3, H, W)`` RGB views."""
        b, _k, _ = coords.shape
        h = w = self.img_size
        origins, rights, cam_ups, forwards = self._camera_extrinsics()
        n_cam = origins.shape[0]
        focal = 1.6

        lin = torch.linspace(-1.0, 1.0, h)
        grid_v, grid_u = torch.meshgrid(lin, lin, indexing="ij")  # (H, W)
        u = grid_u.reshape(-1)  # (P,)
        v = grid_v.reshape(-1)  # (P,)

        # Build camera rays: (N_cam, P, 3).
        ray_dirs = (
            focal * forwards[:, None, :]
            + u[None, :, None] * rights[:, None, :]
            - v[None, :, None] * cam_ups[:, None, :]
        )
        ray_dirs = torch.nn.functional.normalize(ray_dirs, dim=-1)

        # Ray-sphere intersection: t^2 + 2*b_dot*t + c_term = 0 across (B, N_cam, P, K).
        oc = origins[None, :, None, None, :] - coords[:, None, None, :, :]  # (B, N_cam, 1, K, 3)
        d = ray_dirs[None, :, :, None, :]  # (1, N_cam, P, 1, 3)
        b_dot = (oc * d).sum(dim=-1)  # (B, N_cam, P, K)
        c_term = (oc * oc).sum(dim=-1) - radii[:, None, None, :] ** 2  # (B, N_cam, P, K)
        disc = b_dot * b_dot - c_term  # (B, N_cam, P, K)

        valid = disc > 0.0
        sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
        t = -b_dot - sqrt_disc
        valid = valid & (t > 0.0)
        t_masked = torch.where(valid, t, torch.full_like(t, 1e6))

        min_t, nearest_idx = t_masked.min(dim=-1)  # (B, N_cam, P)
        hit_mask = min_t < 1e5

        # Surface hit points and Lambertian shading.
        hit_pts = origins[None, :, None, :] + min_t.unsqueeze(-1) * ray_dirs[None, :, :, :]  # (B, N_cam, P, 3)
        batch_idx = torch.arange(b)[:, None, None]
        hit_centers = coords[batch_idx, nearest_idx]  # (B, N_cam, P, 3)
        normals = torch.nn.functional.normalize(hit_pts - hit_centers, dim=-1)

        light_dir = torch.nn.functional.normalize(
            torch.tensor([0.5, -0.4, 0.8], dtype=torch.float32),
            dim=-1,
        )
        diffuse = torch.clamp((normals * light_dir).sum(dim=-1), min=0.0)
        shading = 0.35 + 0.65 * diffuse  # (B, N_cam, P)

        sphere_colors = self.colors[nearest_idx]  # (B, N_cam, P, 3)
        fg = sphere_colors * shading.unsqueeze(-1)

        # Subtle slate background gradient so depth orientation is visible.
        bg_row = torch.linspace(0.14, 0.06, h).view(1, 1, h, 1).expand(1, n_cam, h, w)
        bg = torch.stack([bg_row * 0.8, bg_row * 1.0, bg_row * 1.3], dim=-1).reshape(1, n_cam, h * w, 3)

        pixels = torch.where(hit_mask.unsqueeze(-1), fg, bg)
        pixels = pixels.clamp(0.0, 1.0).reshape(b, n_cam, h, w, 3).permute(0, 1, 4, 2, 3)
        return pixels.contiguous()

    def render_scene(self, coords: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        """Render a single ``(K, 3)`` scene configuration to ``(3, 3, H, W)``."""
        return self._render_batch(coords.unsqueeze(0), radii.unsqueeze(0)).squeeze(0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "images": self.images[idx],
            "coords": self.coords[idx],
            "radii": self.radii[idx],
            "colors": self.colors,
        }
