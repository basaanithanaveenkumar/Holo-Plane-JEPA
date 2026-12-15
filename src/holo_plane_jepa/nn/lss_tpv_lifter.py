"""Lift-Splat-Shoot (LSS) multi-camera view lifter projecting onto orthogonal TPV planes."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from holo_plane_jepa.nn.attention import MultiHeadSelfAttention
from holo_plane_jepa.nn.mlp import FeedForward
from holo_plane_jepa.registries.instances import VIEW_LIFTERS


@VIEW_LIFTERS.register_module()
class LssTpvViewLifter(nn.Module):
    """Lifts camera tokens via predicted ray depth distributions and splats onto HW, DH, and WD."""

    def __init__(
        self,
        num_cams: int = 3,
        tpv_h: int = 8,
        tpv_w: int = 8,
        tpv_z: int = 4,
        embed_dim: int = 96,
        num_depth_bins: int = 12,
        num_axis_bins: int = 8,
        d_min: float = 1.3,
        d_max: float = 3.4,
        box_bound: float = 0.65,
        focal_length: float = 1.6,
        refine_depth: int = 1,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_cams <= 0 or tpv_h <= 0 or tpv_w <= 0 or tpv_z <= 0:
            raise ValueError("num_cams and TPV grid sizes must be positive integers.")
        if num_depth_bins < 2 or num_axis_bins < 2:
            raise ValueError("num_depth_bins and num_axis_bins must be >= 2.")

        self.num_cams = num_cams
        self.tpv_h = tpv_h
        self.tpv_w = tpv_w
        self.tpv_z = tpv_z
        self.embed_dim = embed_dim
        self.num_depth_bins = num_depth_bins
        self.num_axis_bins = num_axis_bins
        self.d_min = d_min
        self.d_max = d_max
        self.box_bound = box_bound
        self.focal_length = focal_length

        self.hw_tokens = tpv_h * tpv_w
        self.dh_tokens = tpv_z * tpv_h
        self.wd_tokens = tpv_w * tpv_z

        # LSS Lift heads: per-patch categorical ray depth logits + context feature projection.
        self.cam_embed = nn.Parameter(torch.zeros(1, num_cams, 1, embed_dim))
        nn.init.trunc_normal_(self.cam_embed, std=0.02)
        self.depth_net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_depth_bins),
        )
        self.feat_net = nn.Linear(embed_dim, embed_dim)

        # Optional lightweight TPV refinement after splatting (no trailing clamp).
        self.refine_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(refine_depth)])
        self.refine_attns = nn.ModuleList(
            [
                MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(refine_depth)
            ]
        )
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(refine_depth)])
        self.ffns = nn.ModuleList(
            [
                FeedForward(embed_dim=embed_dim, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(refine_depth)
            ]
        )

        origins, rights, cam_ups, forwards = self._build_camera_rig(num_cams)
        self.register_buffer("cam_origins", origins)  # (N_cam, 3)
        self.register_buffer("cam_rights", rights)  # (N_cam, 3)
        self.register_buffer("cam_ups", cam_ups)  # (N_cam, 3)
        self.register_buffer("cam_forwards", forwards)  # (N_cam, 3)
        self.register_buffer("depth_bins", torch.linspace(d_min, d_max, num_depth_bins))  # (D_bins,)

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

    def _compute_frustum_points(self, n_img: int, device: torch.device) -> torch.Tensor:
        """Unproject calibrated camera patches across ray depth bins into 3D world coords."""
        g_h = math.isqrt(n_img)
        g_w = n_img // g_h
        if g_h * g_w != n_img:
            raise ValueError(f"Expected n_img to form a 2D patch grid, got {n_img}.")

        u_centers = -1.0 + (2.0 * torch.arange(g_w, device=device) + 1.0) / float(g_w)  # (G_w,)
        v_centers = -1.0 + (2.0 * torch.arange(g_h, device=device) + 1.0) / float(g_h)  # (G_h,)
        gv, gu = torch.meshgrid(v_centers, u_centers, indexing="ij")  # (G_h, G_w)
        patch_u = gu.reshape(1, n_img, 1)  # (1, N_img, 1)
        patch_v = gv.reshape(1, n_img, 1)  # (1, N_img, 1)

        rays = (
            self.cam_forwards[:, None, :]
            + (patch_u / self.focal_length) * self.cam_rights[:, None, :]
            - (patch_v / self.focal_length) * self.cam_ups[:, None, :]
        )  # (N_cam, N_img, 3)
        pts_3d = (
            self.cam_origins[:, None, None, :]
            + self.depth_bins[None, None, :, None] * rays[:, :, None, :]
        )  # (N_cam, N_img, D_bins, 3)
        return pts_3d.reshape(-1, 3)  # (P, 3)

    def _splat_to_plane(
        self,
        u_coord: torch.Tensor,
        v_coord: torch.Tensor,
        d_coord: torch.Tensor,
        in_box: torch.Tensor,
        size_u: int,
        size_v: int,
        depth_probs_flat: torch.Tensor,
        frustum_feat_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilinearly splat frustum features onto (U, V) and orthogonal depth mass onto (U, V, D_ax)."""
        b, p, d = frustum_feat_flat.shape  # (B, P, D)
        n_uv = size_u * size_v
        n_bins = self.num_axis_bins
        bound = self.box_bound

        u_pos = torch.clamp((u_coord + bound) / (2.0 * bound) * float(size_u - 1), 0.0, float(size_u - 1) - 1e-5)  # (P,)
        v_pos = torch.clamp((v_coord + bound) / (2.0 * bound) * float(size_v - 1), 0.0, float(size_v - 1) - 1e-5)  # (P,)
        d_pos = torch.clamp((d_coord + bound) / (2.0 * bound) * float(n_bins - 1), 0.0, float(n_bins - 1) - 1e-5)  # (P,)

        u0 = u_pos.floor().long()  # (P,)
        v0 = v_pos.floor().long()  # (P,)
        d0 = d_pos.floor().long()  # (P,)
        u1 = torch.clamp(u0 + 1, max=size_u - 1)  # (P,)
        v1 = torch.clamp(v0 + 1, max=size_v - 1)  # (P,)
        d1 = torch.clamp(d0 + 1, max=n_bins - 1)  # (P,)

        du = u_pos - u0.float()  # (P,)
        dv = v_pos - v0.float()  # (P,)
        dd = d_pos - d0.float()  # (P,)
        mask = in_box.float()  # (P,)

        uv_corners = [
            (u0 * size_v + v0, (1.0 - du) * (1.0 - dv) * mask),
            (u0 * size_v + v1, (1.0 - du) * dv * mask),
            (u1 * size_v + v0, du * (1.0 - dv) * mask),
            (u1 * size_v + v1, du * dv * mask),
        ]

        feat_grid = frustum_feat_flat.new_zeros(b, n_uv, d)  # (B, N_uv, D)
        uv_mass = frustum_feat_flat.new_zeros(b, n_uv)  # (B, N_uv)
        depth_mass = frustum_feat_flat.new_zeros(b, n_uv * n_bins)  # (B, N_uv * N_bins)

        for idx_uv, w_uv in uv_corners:
            weighted_f = frustum_feat_flat * w_uv[None, :, None]  # (B, P, D)
            weighted_m = depth_probs_flat * w_uv[None, :]  # (B, P)
            feat_grid.index_add_(dim=1, index=idx_uv, source=weighted_f)
            uv_mass.index_add_(dim=1, index=idx_uv, source=weighted_m)

            idx_d0 = idx_uv * n_bins + d0  # (P,)
            idx_d1 = idx_uv * n_bins + d1  # (P,)
            depth_mass.index_add_(dim=1, index=idx_d0, source=weighted_m * (1.0 - dd)[None, :])
            depth_mass.index_add_(dim=1, index=idx_d1, source=weighted_m * dd[None, :])

        plane_feats = feat_grid / torch.clamp(uv_mass, min=1.0).unsqueeze(-1)  # (B, N_uv, D)
        depth_hist = depth_mass.reshape(b, n_uv, n_bins) + (1e-4 / float(n_bins))  # (B, N_uv, N_bins)
        depth_dist = depth_hist / depth_hist.sum(dim=-1, keepdim=True)  # (B, N_uv, N_bins)
        return plane_feats, depth_dist

    def forward(self, cam_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Lift ``(B, N_cam, N_img, D)`` camera tokens onto TPV planes and depth distributions."""
        b, n_cam, n_img, d = cam_tokens.shape  # (B, N_cam, N_img, D)
        if n_cam != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} cameras, got {n_cam}.")
        if d != self.embed_dim:
            raise ValueError(f"Expected embed_dim {self.embed_dim}, got {d}.")

        # 1. Lift: predict categorical ray depth distributions and camera context features.
        tagged_cams = cam_tokens + self.cam_embed  # (B, N_cam, N_img, D)
        depth_logits = self.depth_net(tagged_cams)  # (B, N_cam, N_img, D_bins)
        cam_depth_probs = torch.softmax(depth_logits, dim=-1)  # (B, N_cam, N_img, D_bins)
        ctx_feat = self.feat_net(tagged_cams)  # (B, N_cam, N_img, D)
        frustum_feat = cam_depth_probs.unsqueeze(-1) * ctx_feat.unsqueeze(-2)  # (B, N_cam, N_img, D_bins, D)

        # 2. Compute 3D frustum coordinates and flatten ray points across cameras & bins.
        pts_3d = self._compute_frustum_points(n_img=n_img, device=cam_tokens.device)  # (P, 3)
        in_box = (pts_3d.abs() <= self.box_bound).all(dim=-1)  # (P,)
        depth_probs_flat = cam_depth_probs.reshape(b, -1)  # (B, P)
        frustum_feat_flat = frustum_feat.reshape(b, -1, d)  # (B, P, D)

        # 3. Splat onto HW (y,x | z-depth), DH (z,y | x-depth), and WD (x,z | y-depth).
        hw, depth_hw = self._splat_to_plane(
            pts_3d[:, 1], pts_3d[:, 0], pts_3d[:, 2], in_box, self.tpv_h, self.tpv_w, depth_probs_flat, frustum_feat_flat
        )  # (B, N_hw, D), (B, N_hw, N_bins)
        dh, depth_dh = self._splat_to_plane(
            pts_3d[:, 2], pts_3d[:, 1], pts_3d[:, 0], in_box, self.tpv_z, self.tpv_h, depth_probs_flat, frustum_feat_flat
        )  # (B, N_dh, D), (B, N_dh, N_bins)
        wd, depth_wd = self._splat_to_plane(
            pts_3d[:, 0], pts_3d[:, 2], pts_3d[:, 1], in_box, self.tpv_w, self.tpv_z, depth_probs_flat, frustum_feat_flat
        )  # (B, N_wd, D), (B, N_wd, N_bins)

        # 4. Cross-plane TPV refinement over splatted features (without norm clamping).
        tpv = torch.cat([hw, dh, wd], dim=1)  # (B, N_tpv, D)
        for norm_a, attn, norm_f, ffn in zip(
            self.refine_norms, self.refine_attns, self.ffn_norms, self.ffns, strict=True
        ):
            tpv = tpv + attn(norm_a(tpv))  # (B, N_tpv, D)
            tpv = tpv + ffn(norm_f(tpv))  # (B, N_tpv, D)

        hw, dh, wd = torch.split(tpv, [self.hw_tokens, self.dh_tokens, self.wd_tokens], dim=1)  # (B, N_p, D)
        return {
            "hw": hw,
            "dh": dh,
            "wd": wd,
            "depth_hw": depth_hw,
            "depth_dh": depth_dh,
            "depth_wd": depth_wd,
            "cam_depth_probs": cam_depth_probs,
        }
