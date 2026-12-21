"""3D-to-2D tri-plane reference pillar geometry, projection, and bilinear sampling.

Extracted from TpvViewLifter to keep geometry math reusable and files concise.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.registries import LAYERS


@LAYERS.register()
class TriPlanePillarProjector(nn.Module):
    """Builds 3D TPV reference pillars, projects them to camera UV, and samples features."""

    def __init__(
        self,
        focal_length: float = 1.6,
        spatial_bias_scale: float = 8.0,
    ) -> None:
        super().__init__()
        if focal_length <= 0.0:
            raise ValueError(f"focal_length must be positive, got {focal_length}.")
        self.focal_length = focal_length
        self.spatial_bias_scale = spatial_bias_scale

    @staticmethod
    def build_tpv_reference_geometry(
        tpv_h: int,
        tpv_w: int,
        tpv_z: int,
        bound: float,
        num_ref_pts: int,
    ) -> tuple[Tensor, Tensor]:
        """Build 3D reference pillars ``(N_tpv, R, 3)`` and normalized 2D coords ``(N_tpv, 2)``."""
        xs = torch.linspace(-bound, bound, tpv_w)  # (W,)
        ys = torch.linspace(-bound, bound, tpv_h)  # (H,)
        zs = torch.linspace(-bound, bound, tpv_z)  # (Z,)
        refs = torch.linspace(-bound, bound, num_ref_pts)  # (R,)

        gy_hw, gx_hw = torch.meshgrid(ys, xs, indexing="ij")
        hw_xy = torch.stack([gx_hw, gy_hw], dim=-1).reshape(-1, 2)  # (H*W, 2)
        ref_hw = torch.cat(
            [
                hw_xy.unsqueeze(1).expand(-1, num_ref_pts, -1),
                refs.view(1, num_ref_pts, 1).expand(hw_xy.shape[0], -1, -1),
            ],
            dim=-1,
        )  # (H*W, R, 3)

        gz_dh, gy_dh = torch.meshgrid(zs, ys, indexing="ij")
        dh_yz = torch.stack([gy_dh, gz_dh], dim=-1).reshape(-1, 2)  # (Z*H, 2)
        ref_dh = torch.cat(
            [
                refs.view(1, num_ref_pts, 1).expand(dh_yz.shape[0], -1, -1),
                dh_yz.unsqueeze(1).expand(-1, num_ref_pts, -1),
            ],
            dim=-1,
        )  # (Z*H, R, 3)

        gx_wd, gz_wd = torch.meshgrid(xs, zs, indexing="ij")
        wd_xz = torch.stack([gx_wd, gz_wd], dim=-1).reshape(-1, 2)  # (W*Z, 2)
        ref_wd = torch.cat(
            [
                wd_xz[:, 0:1].unsqueeze(1).expand(-1, num_ref_pts, -1),
                refs.view(1, num_ref_pts, 1).expand(wd_xz.shape[0], -1, -1),
                wd_xz[:, 1:2].unsqueeze(1).expand(-1, num_ref_pts, -1),
            ],
            dim=-1,
        )  # (W*Z, R, 3)

        ref_pts = torch.cat([ref_hw, ref_dh, ref_wd], dim=0)  # (N_tpv, R, 3)
        plane_coords = torch.cat([hw_xy, dh_yz, wd_xz], dim=0) / max(bound, 1e-6)  # (N_tpv, 2)
        return ref_pts, plane_coords

    @staticmethod
    def build_camera_rig(num_cams: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Build calibrated camera origins and orthonormal ``(right, up, forward)`` bases."""
        if num_cams == 3:
            origins = torch.tensor(
                [[0.0, -0.35, 2.35], [2.35, 0.0, 0.20], [0.0, -2.35, 0.20]],
                dtype=torch.float32,
            )  # (3, 3)
            ups = torch.tensor(
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )  # (3, 3)
        else:
            angles = torch.linspace(0.0, 2.0 * math.pi, num_cams + 1)[:-1]  # (N_cam,)
            origins = torch.stack(
                [
                    2.35 * torch.cos(angles),
                    2.35 * torch.sin(angles),
                    torch.full_like(angles, 0.4),
                ],
                dim=-1,
            )  # (N_cam, 3)
            ups = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).expand(num_cams, -1)

        forwards = F.normalize(-origins, dim=-1)  # (N_cam, 3)
        rights = F.normalize(torch.linalg.cross(forwards, ups, dim=-1), dim=-1)  # (N_cam, 3)
        cam_ups = F.normalize(torch.linalg.cross(rights, forwards, dim=-1), dim=-1)  # (N_cam, 3)
        return origins, rights, cam_ups, forwards

    def project_to_cameras(
        self,
        ref_pts: Tensor,
        cam_origins: Tensor,
        cam_rights: Tensor,
        cam_ups: Tensor,
        cam_forwards: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project 3D reference points onto camera ``(u, v)`` coordinates in ``[-1, 1]^2``."""
        rel = ref_pts.unsqueeze(0) - cam_origins[:, None, None, :]  # (N_cam, N_tpv, R, 3)
        depth = (rel * cam_forwards[:, None, None, :]).sum(dim=-1)  # (N_cam, N_tpv, R)
        safe_depth = torch.clamp(depth, min=1e-3)  # (N_cam, N_tpv, R)

        u = self.focal_length * (rel * cam_rights[:, None, None, :]).sum(dim=-1) / safe_depth
        v = -self.focal_length * (rel * cam_ups[:, None, None, :]).sum(dim=-1) / safe_depth
        uv = torch.stack([u, v], dim=-1)  # (N_cam, N_tpv, R, 2)
        valid = (depth > 0.1) & (u.abs() <= 1.05) & (v.abs() <= 1.05)  # (N_cam, N_tpv, R)
        return uv, valid

    def compute_patch_uv_and_bias(
        self,
        num_cams: int,
        n_img: int,
        uv: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor, int, int]:
        """Compute camera patch ``(u, v)`` centers and 3D-to-2D spatial attention bias."""
        g_h = math.isqrt(n_img)
        g_w = n_img // g_h
        if g_h * g_w != n_img:
            raise ValueError(f"Expected n_img to form a 2D patch grid, got {n_img}.")

        u_centers = -1.0 + (2.0 * torch.arange(g_w, device=uv.device) + 1.0) / float(g_w)
        v_centers = -1.0 + (2.0 * torch.arange(g_h, device=uv.device) + 1.0) / float(g_h)
        gv, gu = torch.meshgrid(v_centers, u_centers, indexing="ij")  # (G_h, G_w)
        patch_uv = torch.stack([gu, gv], dim=-1).reshape(n_img, 2)  # (N_img, 2)

        diff = uv.unsqueeze(3) - patch_uv[None, None, None, :, :]  # (N_cam, N_tpv, R, N_img, 2)
        dist_sq = diff.pow(2).sum(dim=-1)  # (N_cam, N_tpv, R, N_img)
        dist_sq = torch.where(valid.unsqueeze(-1), dist_sq, torch.full_like(dist_sq, 10.0))
        min_dist_sq = dist_sq.min(dim=2).values  # (N_cam, N_tpv, N_img)

        n_tpv = uv.shape[1]
        spatial_bias = (-self.spatial_bias_scale * min_dist_sq).permute(1, 0, 2)
        spatial_bias = spatial_bias.reshape(1, 1, n_tpv, num_cams * n_img)
        return patch_uv, spatial_bias, g_h, g_w

    def forward(
        self,
        tagged_cams: Tensor,
        uv: Tensor,
        valid: Tensor,
        grid_h: int,
        grid_w: int,
    ) -> Tensor:
        """Bilinearly sample ``tagged_cams`` at projected ``uv`` pillars and pool valid hits."""
        b, n_cam, _, d = tagged_cams.shape  # (B, N_cam, N_img, D)
        n_tpv, num_ref_pts = uv.shape[1], uv.shape[2]
        # Step 1: reshape camera token grid to 2D spatial feature maps.
        cam_grid = tagged_cams.reshape(b * n_cam, grid_h, grid_w, d).permute(0, 3, 1, 2)
        uv_grid = uv.unsqueeze(0).expand(b, -1, -1, -1, -1).reshape(
            b * n_cam, n_tpv, num_ref_pts, 2
        )  # (B*N_cam, N_tpv, R, 2)
        # Step 2: bilinearly sample projected reference points across camera feature maps.
        sampled = F.grid_sample(
            cam_grid,
            uv_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B*N_cam, D, N_tpv, R)
        sampled = sampled.reshape(b, n_cam, d, n_tpv, num_ref_pts)  # (B, N_cam, D, N_tpv, R)
        # Step 3: average valid camera/pillar samples per TPV token.
        valid_mask = valid[None, :, None, :, :].to(sampled.dtype)  # (1, N_cam, 1, N_tpv, R)
        pooled = (sampled * valid_mask).sum(dim=(1, 4)) / torch.clamp(
            valid_mask.sum(dim=(1, 4)), min=1.0
        )  # (B, D, N_tpv)
        return pooled.transpose(1, 2)  # (B, N_tpv, D)
