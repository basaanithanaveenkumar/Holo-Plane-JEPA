"""Camera-calibrated TPVFormer-style multi-camera view lifter onto HW, DH, and WD planes."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.nn.attention import MultiHeadSelfAttention
from holo_plane_jepa.nn.cross_attention import MultiHeadCrossAttention
from holo_plane_jepa.nn.mlp import FeedForward
from holo_plane_jepa.registries.instances import VIEW_LIFTERS


@VIEW_LIFTERS.register_module()
class TpvViewLifter(nn.Module):
    """Lifts multi-camera tokens onto HW, DH, WD via 3D-to-2D projection + spatial cross-attention."""

    def __init__(
        self,
        num_cams: int = 3,
        tpv_h: int = 8,
        tpv_w: int = 8,
        tpv_z: int = 4,
        embed_dim: int = 96,
        num_heads: int = 4,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        box_bound: float = 0.65,
        num_ref_pts: int = 4,
        focal_length: float = 1.6,
        spatial_bias_scale: float = 8.0,
    ) -> None:
        super().__init__()
        if num_cams <= 0 or tpv_h <= 0 or tpv_w <= 0 or tpv_z <= 0:
            raise ValueError("num_cams and TPV grid sizes must be positive integers.")

        self.num_cams = num_cams
        self.tpv_h = tpv_h
        self.tpv_w = tpv_w
        self.tpv_z = tpv_z
        self.embed_dim = embed_dim
        self.box_bound = box_bound
        self.num_ref_pts = num_ref_pts
        self.focal_length = focal_length
        self.spatial_bias_scale = spatial_bias_scale

        self.hw_tokens = tpv_h * tpv_w
        self.dh_tokens = tpv_z * tpv_h
        self.wd_tokens = tpv_w * tpv_z

        # Learnable plane queries + explicit 2D plane and camera-patch coordinate projections.
        self.hw_queries = nn.Parameter(torch.zeros(1, self.hw_tokens, embed_dim))
        self.dh_queries = nn.Parameter(torch.zeros(1, self.dh_tokens, embed_dim))
        self.wd_queries = nn.Parameter(torch.zeros(1, self.wd_tokens, embed_dim))
        self.cam_embed = nn.Parameter(torch.zeros(1, num_cams, 1, embed_dim))
        nn.init.trunc_normal_(self.hw_queries, std=0.02)
        nn.init.trunc_normal_(self.dh_queries, std=0.02)
        nn.init.trunc_normal_(self.wd_queries, std=0.02)
        nn.init.trunc_normal_(self.cam_embed, std=0.02)

        self.plane_pos_proj = nn.Linear(2, embed_dim)
        self.cam_pos_proj = nn.Linear(2, embed_dim)

        # Register 3D reference pillars (N_tpv, R, 3), 2D plane coords (N_tpv, 2), and camera bases.
        ref_pts, plane_coords = self._build_tpv_reference_geometry(
            tpv_h=tpv_h,
            tpv_w=tpv_w,
            tpv_z=tpv_z,
            bound=box_bound,
            num_ref_pts=num_ref_pts,
        )
        self.register_buffer("ref_pts", ref_pts)  # (N_tpv, R, 3)
        self.register_buffer("plane_coords", plane_coords)  # (N_tpv, 2)

        origins, rights, cam_ups, forwards = self._build_camera_rig(num_cams)
        self.register_buffer("cam_origins", origins)  # (N_cam, 3)
        self.register_buffer("cam_rights", rights)  # (N_cam, 3)
        self.register_buffer("cam_ups", cam_ups)  # (N_cam, 3)
        self.register_buffer("cam_forwards", forwards)  # (N_cam, 3)

        self.cross_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.cross_attns = nn.ModuleList(
            [
                MultiHeadCrossAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.self_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.self_attns = nn.ModuleList(
            [
                MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(depth)])
        self.ffns = nn.ModuleList(
            [
                FeedForward(embed_dim=embed_dim, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        # Note: No trailing LayerNorm (out_norm) so variance regularizers are not scale-clamped.

    @staticmethod
    def _build_tpv_reference_geometry(
        tpv_h: int,
        tpv_w: int,
        tpv_z: int,
        bound: float,
        num_ref_pts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build 3D reference pillars (N_tpv, R, 3) and normalized 2D coordinates (N_tpv, 2)."""
        xs = torch.linspace(-bound, bound, tpv_w)
        ys = torch.linspace(-bound, bound, tpv_h)
        zs = torch.linspace(-bound, bound, tpv_z)
        refs = torch.linspace(-bound, bound, num_ref_pts)

        # HW plane: (tpv_h, tpv_w) over (y, x), swept along z.
        gy_hw, gx_hw = torch.meshgrid(ys, xs, indexing="ij")
        hw_xy = torch.stack([gx_hw, gy_hw], dim=-1).reshape(-1, 2)  # (H*W, 2)
        ref_hw = torch.cat(
            [
                hw_xy.unsqueeze(1).expand(-1, num_ref_pts, -1),
                refs.view(1, num_ref_pts, 1).expand(hw_xy.shape[0], -1, -1),
            ],
            dim=-1,
        )  # (H*W, R, 3)

        # DH plane: (tpv_z, tpv_h) over (z, y), swept along x.
        gz_dh, gy_dh = torch.meshgrid(zs, ys, indexing="ij")
        dh_yz = torch.stack([gy_dh, gz_dh], dim=-1).reshape(-1, 2)  # (Z*H, 2)
        ref_dh = torch.cat(
            [
                refs.view(1, num_ref_pts, 1).expand(dh_yz.shape[0], -1, -1),
                dh_yz.unsqueeze(1).expand(-1, num_ref_pts, -1),
            ],
            dim=-1,
        )  # (Z*H, R, 3)

        # WD plane: (tpv_w, tpv_z) over (x, z), swept along y.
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
    def _build_camera_rig(num_cams: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build calibrated camera origins and orthonormal (right, up, forward) bases."""
        if num_cams == 3:
            origins = torch.tensor(
                [[0.0, -0.35, 2.35], [2.35, 0.0, 0.20], [0.0, -2.35, 0.20]],
                dtype=torch.float32,
            )
            ups = torch.tensor(
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
        else:
            angles = torch.linspace(0.0, 2.0 * math.pi, num_cams + 1)[:-1]
            origins = torch.stack(
                [2.35 * torch.cos(angles), 2.35 * torch.sin(angles), torch.full_like(angles, 0.4)],
                dim=-1,
            )
            ups = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).expand(num_cams, -1)

        forwards = F.normalize(-origins, dim=-1)
        rights = F.normalize(torch.linalg.cross(forwards, ups, dim=-1), dim=-1)
        cam_ups = F.normalize(torch.linalg.cross(rights, forwards, dim=-1), dim=-1)
        return origins, rights, cam_ups, forwards

    def _project_to_cameras(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Project 3D reference points onto camera (u, v) coordinates in [-1, 1]^2."""
        rel = self.ref_pts.unsqueeze(0) - self.cam_origins[:, None, None, :]  # (N_cam, N_tpv, R, 3)
        depth = (rel * self.cam_forwards[:, None, None, :]).sum(dim=-1)  # (N_cam, N_tpv, R)
        safe_depth = torch.clamp(depth, min=1e-3)  # (N_cam, N_tpv, R)

        u = self.focal_length * (rel * self.cam_rights[:, None, None, :]).sum(dim=-1) / safe_depth  # (N_cam, N_tpv, R)
        v = -self.focal_length * (rel * self.cam_ups[:, None, None, :]).sum(dim=-1) / safe_depth  # (N_cam, N_tpv, R)
        uv = torch.stack([u, v], dim=-1)  # (N_cam, N_tpv, R, 2)
        valid = (depth > 0.1) & (u.abs() <= 1.05) & (v.abs() <= 1.05)  # (N_cam, N_tpv, R)
        return uv, valid

    def _compute_patch_uv_and_bias(
        self,
        n_img: int,
        uv: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Compute camera patch (u, v) centers and 3D-to-2D spatial cross-attention bias."""
        g_h = math.isqrt(n_img)
        g_w = n_img // g_h
        if g_h * g_w != n_img:
            raise ValueError(f"Expected n_img to form a 2D patch grid, got {n_img}.")

        u_centers = -1.0 + (2.0 * torch.arange(g_w, device=uv.device) + 1.0) / float(g_w)  # (G_w,)
        v_centers = -1.0 + (2.0 * torch.arange(g_h, device=uv.device) + 1.0) / float(g_h)  # (G_h,)
        gv, gu = torch.meshgrid(v_centers, u_centers, indexing="ij")  # (G_h, G_w)
        patch_uv = torch.stack([gu, gv], dim=-1).reshape(n_img, 2)  # (N_img, 2)

        # Squared distance from each projected ref point to every patch center: (N_cam, N_tpv, R, N_img).
        diff = uv.unsqueeze(3) - patch_uv[None, None, None, :, :]  # (N_cam, N_tpv, R, N_img, 2)
        dist_sq = diff.pow(2).sum(dim=-1)  # (N_cam, N_tpv, R, N_img)
        dist_sq = torch.where(valid.unsqueeze(-1), dist_sq, torch.full_like(dist_sq, 10.0))  # (N_cam, N_tpv, R, N_img)
        min_dist_sq = dist_sq.min(dim=2).values  # (N_cam, N_tpv, N_img)

        n_tpv = uv.shape[1]
        spatial_bias = (-self.spatial_bias_scale * min_dist_sq).permute(1, 0, 2)  # (N_tpv, N_cam, N_img)
        spatial_bias = spatial_bias.reshape(1, 1, n_tpv, self.num_cams * n_img)  # (1, 1, N_tpv, N_cam * N_img)
        return patch_uv, spatial_bias, g_h, g_w

    def forward(self, cam_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Lift ``(B, N_cam, N_img, D)`` camera tokens onto ``hw``, ``dh``, ``wd`` planes."""
        b, n_cam, n_img, d = cam_tokens.shape  # (B, N_cam, N_img, D)
        if n_cam != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} cameras, got {n_cam}.")
        if d != self.embed_dim:
            raise ValueError(f"Expected embed_dim {self.embed_dim}, got {d}.")

        # 1. Project 3D TPV reference pillars to camera (u, v) and build spatial patch bias.
        uv, valid = self._project_to_cameras()  # (N_cam, N_tpv, R, 2), (N_cam, N_tpv, R)
        patch_uv, spatial_bias, g_h, g_w = self._compute_patch_uv_and_bias(n_img, uv, valid)

        # 2. Tag camera tokens with camera ID and 2D patch coordinate embeddings.
        cam_pos = self.cam_pos_proj(patch_uv).view(1, 1, n_img, d)  # (1, 1, N_img, D)
        tagged_cams = cam_tokens + self.cam_embed + cam_pos  # (B, N_cam, N_img, D)
        memory = tagged_cams.flatten(1, 2)  # (B, N_cam * N_img, D)

        # 3. Bilinearly sample camera features at projected 3D->2D reference coordinates.
        cam_grid = tagged_cams.reshape(b * n_cam, g_h, g_w, d).permute(0, 3, 1, 2)  # (B*N_cam, D, G_h, G_w)
        uv_grid = uv.unsqueeze(0).expand(b, -1, -1, -1, -1).reshape(
            b * n_cam, uv.shape[1], self.num_ref_pts, 2
        )  # (B*N_cam, N_tpv, R, 2)
        sampled = F.grid_sample(
            cam_grid,
            uv_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B*N_cam, D, N_tpv, R)
        sampled = sampled.reshape(b, n_cam, d, uv.shape[1], self.num_ref_pts)  # (B, N_cam, D, N_tpv, R)
        valid_mask = valid[None, :, None, :, :].to(sampled.dtype)  # (1, N_cam, 1, N_tpv, R)
        sampled = (sampled * valid_mask).sum(dim=(1, 4)) / torch.clamp(
            valid_mask.sum(dim=(1, 4)), min=1.0
        )  # (B, D, N_tpv)
        sampled_tpv = sampled.transpose(1, 2)  # (B, N_tpv, D)

        # 4. Initialize tri-plane queries with explicit 2D plane coords + 3D->2D sampled features.
        q_hw = self.hw_queries.expand(b, -1, -1)  # (B, H*W, D)
        q_dh = self.dh_queries.expand(b, -1, -1)  # (B, Z*H, D)
        q_wd = self.wd_queries.expand(b, -1, -1)  # (B, W*Z, D)
        plane_pos = self.plane_pos_proj(self.plane_coords).unsqueeze(0)  # (1, N_tpv, D)
        tpv = torch.cat([q_hw, q_dh, q_wd], dim=1) + plane_pos + sampled_tpv  # (B, N_tpv, D)

        # 5. Refine via spatially biased cross-view attention, cross-plane self-attention, and MLP.
        for cross_norm, cross_attn, self_norm, self_attn, ffn_norm, ffn in zip(
            self.cross_norms,
            self.cross_attns,
            self.self_norms,
            self.self_attns,
            self.ffn_norms,
            self.ffns,
            strict=True,
        ):
            tpv = tpv + cross_attn(cross_norm(tpv), memory, attn_bias=spatial_bias)  # (B, N_tpv, D)
            tpv = tpv + self_attn(self_norm(tpv))  # (B, N_tpv, D)
            tpv = tpv + ffn(ffn_norm(tpv))  # (B, N_tpv, D)

        # 6. Split unified tri-plane sequence into HW, DH, and WD without clamping norm.
        hw, dh, wd = torch.split(
            tpv,
            [self.hw_tokens, self.dh_tokens, self.wd_tokens],
            dim=1,
        )  # (B, N_hw, D), (B, N_dh, D), (B, N_wd, D)
        return {"hw": hw, "dh": dh, "wd": wd}
