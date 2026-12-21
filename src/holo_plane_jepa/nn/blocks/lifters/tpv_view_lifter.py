"""Camera-calibrated TPVFormer-style multi-camera view lifter onto HW, DH, and WD planes."""

import torch
from torch import Tensor, nn

from holo_plane_jepa.core.registries import BLOCKS
from holo_plane_jepa.nn.layers.attention.multi_head_cross_attention import (
    MultiHeadCrossAttention,
)
from holo_plane_jepa.nn.layers.attention.multi_head_self_attention import (
    MultiHeadSelfAttention,
)
from holo_plane_jepa.nn.layers.feedforward.feed_forward import FeedForward
from holo_plane_jepa.nn.layers.geometry.triplane_pillar_projector import (
    TriPlanePillarProjector,
)


@BLOCKS.register()
class TpvViewLifter(nn.Module):
    """Lifts multi-camera tokens onto HW, DH, WD via 3D-to-2D projection and cross-attention."""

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
        self.projector = TriPlanePillarProjector(
            focal_length=focal_length,
            spatial_bias_scale=spatial_bias_scale,
        )

        ref_pts, plane_coords = self.projector.build_tpv_reference_geometry(
            tpv_h=tpv_h,
            tpv_w=tpv_w,
            tpv_z=tpv_z,
            bound=box_bound,
            num_ref_pts=num_ref_pts,
        )
        self.register_buffer("ref_pts", ref_pts)  # (N_tpv, R, 3)
        self.register_buffer("plane_coords", plane_coords)  # (N_tpv, 2)

        origins, rights, cam_ups, forwards = self.projector.build_camera_rig(num_cams)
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

    def _project_to_cameras(self) -> tuple[Tensor, Tensor]:
        """Project registered 3D reference pillars onto camera ``(u, v)`` coordinates."""
        return self.projector.project_to_cameras(
            self.ref_pts,  # type: ignore[arg-type]
            self.cam_origins,  # type: ignore[arg-type]
            self.cam_rights,  # type: ignore[arg-type]
            self.cam_ups,  # type: ignore[arg-type]
            self.cam_forwards,  # type: ignore[arg-type]
        )

    def forward(self, cam_tokens: Tensor) -> dict[str, Tensor]:
        """Lift ``(B, N_cam, N_img, D)`` camera tokens onto ``hw``, ``dh``, ``wd`` planes."""
        b, n_cam, n_img, d = cam_tokens.shape  # (B, N_cam, N_img, D)
        if n_cam != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} cameras, got {n_cam}.")
        if d != self.embed_dim:
            raise ValueError(f"Expected embed_dim {self.embed_dim}, got {d}.")

        # Step 1: project 3D TPV reference pillars to camera (u, v) and build spatial patch bias.
        uv, valid = self._project_to_cameras()  # (N_cam, N_tpv, R, 2), (N_cam, N_tpv, R)
        patch_uv, spatial_bias, g_h, g_w = self.projector.compute_patch_uv_and_bias(
            self.num_cams, n_img, uv, valid
        )

        # Step 2: tag camera tokens with camera ID and 2D patch coordinate embeddings.
        cam_pos = self.cam_pos_proj(patch_uv).view(1, 1, n_img, d)  # (1, 1, N_img, D)
        tagged_cams = cam_tokens + self.cam_embed + cam_pos  # (B, N_cam, N_img, D)
        memory = tagged_cams.flatten(1, 2)  # (B, N_cam * N_img, D)

        # Step 3: bilinearly sample camera features at projected 3D->2D reference coordinates.
        sampled_tpv = self.projector(tagged_cams, uv, valid, g_h, g_w)  # (B, N_tpv, D)

        # Step 4: initialize tri-plane queries with explicit 2D plane coords + sampled features.
        q_hw = self.hw_queries.expand(b, -1, -1)  # (B, H*W, D)
        q_dh = self.dh_queries.expand(b, -1, -1)  # (B, Z*H, D)
        q_wd = self.wd_queries.expand(b, -1, -1)  # (B, W*Z, D)
        plane_pos = self.plane_pos_proj(self.plane_coords).unsqueeze(0)  # (1, N_tpv, D)
        tpv = torch.cat([q_hw, q_dh, q_wd], dim=1) + plane_pos + sampled_tpv  # (B, N_tpv, D)

        # Step 5: refine via spatially biased cross-view attention, cross-plane self-attention, MLP.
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

        # Step 6: split unified tri-plane sequence into HW, DH, and WD without clamping norm.
        hw, dh, wd = torch.split(tpv, [self.hw_tokens, self.dh_tokens, self.wd_tokens], dim=1)
        return {"hw": hw, "dh": dh, "wd": wd}
