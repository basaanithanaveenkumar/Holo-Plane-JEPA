"""ViT backbone, TPV lifter, and predictor attention map visualizers."""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer
from holo_plane_jepa.core.registries import VISUALIZERS
from holo_plane_jepa.visualization.image_canvas import ImageCanvas


@VISUALIZERS.register()
class AttentionVisualizer(BaseVisualizer):
    """Renders ViT head overlays/raw maps, TPV self/cross attention, and predictor attention."""

    PLANE_ORDER = ("hw", "dh", "wd")

    def __init__(self, tile_size: int = 96, max_heads: int = 8) -> None:
        self.tile_size = tile_size
        self.max_heads = max_heads

    @staticmethod
    def set_attention_capture(model: nn.Module, enabled: bool) -> None:
        """Enable or disable attention-weight capture on all attention modules."""
        for module in model.modules():
            if hasattr(module, "capture_attn"):
                mod: Any = module
                mod.capture_attn = enabled
                if not enabled and hasattr(module, "last_attn_weights"):
                    mod.last_attn_weights = None

    @staticmethod
    def _overlay_heatmap(img: Tensor, attn_2d: Tensor, tile_size: int) -> Tensor:
        normed = attn_2d.detach().float().cpu()
        lo, hi = float(normed.min()), float(normed.max())
        normed = ((normed - lo) / max(hi - lo, 1e-6)).pow(0.75)
        heat = F.interpolate(
            normed.unsqueeze(0).unsqueeze(0),
            size=(tile_size, tile_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        heat = torch.clamp(heat, 0.0, 1.0)
        heat_rgb = ImageCanvas.viridis_rgb(heat)
        base_rgb = F.interpolate(
            img.unsqueeze(0).float().cpu(),
            size=(tile_size, tile_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        alpha = (0.25 + 0.65 * heat).unsqueeze(0)
        blended = torch.clamp((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0.0, 1.0)
        return ImageCanvas.resize_tile(blended, tile_size, mode="bilinear")

    @classmethod
    def build_vit_attention_overlay_panel(
        cls,
        images: Tensor,
        vit_attn: Tensor,
        tile_size: int = 96,
        max_heads: int = 8,
    ) -> Tensor:
        """Build ViT backbone attention grid: [Ref Cam, Mean, Head 0..K-1] overlaid on image."""
        sample_imgs = images[0].detach().float().cpu()
        n_cam = min(3, sample_imgs.shape[0])
        cam_attn = vit_attn[:n_cam].detach().float().cpu()
        n_img = cam_attn.shape[-1]
        g_h = math.isqrt(n_img)
        g_w, center_q = n_img // g_h, n_img // 2
        n_heads = min(max_heads, cam_attn.shape[1])

        rows: list[list[Tensor]] = []
        for c_idx in range(n_cam):
            img = sample_imgs[c_idx]
            img = img.expand(3, -1, -1) if img.shape[0] == 1 else img[:3]
            lo, hi = float(img.min()), float(img.max())
            if lo < 0.0 or hi > 1.0:
                img = (img - lo) / max(hi - lo, 1e-6)
            head_maps = cam_attn[c_idx, :, center_q, :].reshape(-1, g_h, g_w)
            tiles = [
                ImageCanvas.resize_tile(img, tile_size, mode="bilinear"),
                cls._overlay_heatmap(img, head_maps.mean(dim=0), tile_size),
            ]
            tiles.extend(cls._overlay_heatmap(img, head_maps[h], tile_size) for h in range(n_heads))
            rows.append(tiles)
        return ImageCanvas.pack_grid(rows)

    @classmethod
    def build_vit_attention_heads_raw_panel(
        cls,
        images: Tensor,
        vit_attn: Tensor,
        tile_size: int = 96,
        max_heads: int = 8,
    ) -> Tensor:
        """Build ViT raw head maps with reference camera image as Column 0."""
        cam_tiles = ImageCanvas.get_camera_tiles(images, tile_size, num_cams=3)
        cam_attn = vit_attn[:3].detach().float().cpu()
        n_img = cam_attn.shape[-1]
        g_h = math.isqrt(n_img)
        g_w, center_q = n_img // g_h, n_img // 2
        n_heads = min(max_heads, cam_attn.shape[1])

        rows: list[list[Tensor]] = []
        for c_idx in range(cam_attn.shape[0]):
            head_maps = cam_attn[c_idx, :n_heads, center_q, :].reshape(n_heads, g_h, g_w)
            tiles = [cam_tiles[c_idx]]
            for h_idx in range(n_heads):
                hm = head_maps[h_idx]
                hm_norm = (hm - hm.min()) / max(float((hm.max() - hm.min()).item()), 1e-6)
                up = F.interpolate(
                    hm_norm.unsqueeze(0).unsqueeze(0),
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                tiles.append(ImageCanvas.resize_tile(ImageCanvas.viridis_rgb(up), tile_size, mode="bilinear"))
            rows.append(tiles)
        return ImageCanvas.pack_grid(rows)

    @classmethod
    def build_tpv_plane_attention_panel(
        cls,
        images: Tensor,
        self_attn: Tensor,
        cross_attn: Tensor,
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 3x3 TPV attention panel: Ref Cams, Self-Attn, Cross-Attn."""
        cam_tiles = ImageCanvas.get_camera_tiles(images, tile_size, num_cams=3)
        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        self_splits = torch.split(self_attn[0].detach().float().cpu().mean(dim=(0, 1)), counts)
        cross_splits = torch.split(cross_attn[0].detach().float().cpu().max(dim=-1).values.mean(dim=0), counts)

        row_self, row_cross = [], []
        for idx, plane in enumerate(cls.PLANE_ORDER):
            h_p, w_p = plane_shapes[plane]
            s_map = self_splits[idx].reshape(h_p, w_p)
            s_norm = (s_map - s_map.min()) / max(float((s_map.max() - s_map.min()).item()), 1e-6)
            row_self.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(s_norm), tile_size, mode="nearest"))
            c_map = cross_splits[idx].reshape(h_p, w_p)
            c_norm = (c_map - c_map.min()) / max(float((c_map.max() - c_map.min()).item()), 1e-6)
            row_cross.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(c_norm), tile_size, mode="nearest"))
        return ImageCanvas.pack_grid([cam_tiles, row_self, row_cross])

    @classmethod
    def build_predictor_attention_panel(
        cls,
        images: Tensor,
        pred_attns: dict[str, Tensor],
        target_indices: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 3x3 predictor TPV attention panel: Ref Cams, Spatial Target Attn, Token Matrix."""
        cam_tiles = ImageCanvas.get_camera_tiles(images, tile_size, num_cams=3)
        row_spatial, row_matrix = [], []
        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            idx0 = target_indices[plane][0].detach().long().cpu()
            n_tgt = idx0.numel()
            attn0 = pred_attns[plane][0].detach().float().cpu().mean(dim=0)
            tgt_rows = attn0[-n_tgt:, :]
            tgt_sal = tgt_rows[:, -n_tgt:].mean(dim=0)
            tgt_sal = (tgt_sal - tgt_sal.min()) / max(float((tgt_sal.max() - tgt_sal.min()).item()), 1e-6)
            canvas = torch.zeros(h_p * w_p)
            canvas[idx0] = tgt_sal
            row_spatial.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(canvas.reshape(h_p, w_p)), tile_size))
            mat_norm = (tgt_rows - tgt_rows.min()) / max(float((tgt_rows.max() - tgt_rows.min()).item()), 1e-6)
            row_matrix.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(mat_norm), tile_size, mode="bilinear"))
        return ImageCanvas.pack_grid([cam_tiles, row_spatial, row_matrix])

    def render(self, images: Tensor, vit_attn: Tensor) -> Tensor:
        """Render the default ViT attention overlay panel."""
        return self.build_vit_attention_overlay_panel(
            images=images,
            vit_attn=vit_attn,
            tile_size=self.tile_size,
            max_heads=self.max_heads,
        )
