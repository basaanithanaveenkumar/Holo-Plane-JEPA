"""Batch similarity, ICA reference point projection, and CVHA cross-plane affinity panels."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer
from holo_plane_jepa.core.registries import VISUALIZERS
from holo_plane_jepa.visualization.image_canvas import ImageCanvas


@VISUALIZERS.register()
class TpvAffinityVisualizer(BaseVisualizer):
    """Renders batch similarity matrices, ICA 3D-to-2D pillar hits, and CVHA affinity maps."""

    PLANE_ORDER = ("hw", "dh", "wd")

    def __init__(self, tile_size: int = 96) -> None:
        self.tile_size = tile_size

    @classmethod
    def build_batch_similarity_and_cos_err(
        cls,
        pred_planes: dict[str, Tensor],
        target_planes: dict[str, Tensor],
        target_indices: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> tuple[Tensor, dict[str, float]]:
        """Render 2x3 panel: Row 1 = 1 - cos(pred, tgt) error, Row 2 = B x B batch sim matrix."""
        row_err, row_sim = [], []
        metrics: dict[str, float] = {}

        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            pred_sel, tgt_sel = ImageCanvas.select_best_mode(
                pred_planes[plane].detach().float().cpu(),
                target_planes[plane].detach().float().cpu(),
            )
            cos_tok = torch.clamp((1.0 - F.cosine_similarity(pred_sel[0], tgt_sel[0], dim=-1)) * 0.5, 0.0, 1.0)
            canvas = torch.zeros(h_p * w_p)
            canvas[target_indices[plane][0].detach().long().cpu()] = cos_tok
            row_err.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(canvas.reshape(h_p, w_p)), tile_size))

            p_vec = F.normalize(pred_sel.mean(dim=1), dim=-1)
            t_vec = F.normalize(tgt_sel.mean(dim=1), dim=-1)
            raw_mat = p_vec @ t_vec.T
            sim_mat = (raw_mat + 1.0) * 0.5
            row_sim.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(sim_mat), tile_size, mode="nearest"))

            b = sim_mat.shape[0]
            diag_cos = float(raw_mat.diag().mean().item())
            if b > 1:
                off_cos = float(raw_mat[~torch.eye(b, dtype=torch.bool)].mean().item())
                top1 = float((raw_mat.argmax(dim=1) == torch.arange(b)).float().mean().item())
            else:
                off_cos, top1 = diag_cos, 1.0
            metrics[f"diag/diag_cos_{plane}"] = diag_cos
            metrics[f"diag/off_diag_cos_{plane}"] = off_cos
            metrics[f"diag/eval_top1_{plane}"] = top1

        panel = torch.cat([torch.cat(row_err, dim=2), torch.cat(row_sim, dim=2)], dim=1)
        return panel, metrics

    @classmethod
    def build_ica_ref_points_panel(
        cls,
        images: Tensor,
        view_lifter: nn.Module,
        planes: dict[str, Tensor],
        tile_size: int = 96,
    ) -> Tensor:
        """Project peak HW cell's 3D pillar points onto Cam 0/1/2 RGB images."""
        uv, valid = view_lifter._project_to_cameras()  # type: ignore[operator]
        peak_hw = int(planes["hw"][0].detach().norm(dim=-1).argmax().item())
        sample_imgs = images[0].detach().float().cpu()
        n_cam = min(3, sample_imgs.shape[0])

        tiles: list[Tensor] = []
        for c_idx in range(n_cam):
            img = sample_imgs[c_idx]
            img = img.expand(3, -1, -1) if img.shape[0] == 1 else img[:3]
            lo, hi = float(img.min()), float(img.max())
            if lo < 0.0 or hi > 1.0:
                img = (img - lo) / max(hi - lo, 1e-6)
            tile = ImageCanvas.resize_tile(img, tile_size, mode="bilinear")
            pts_uv = uv[c_idx, peak_hw].detach().cpu()
            pts_valid = valid[c_idx, peak_hw].detach().cpu()
            for r_idx in range(pts_uv.shape[0]):
                if not bool(pts_valid[r_idx].item()):
                    continue
                px = int(((float(pts_uv[r_idx, 0].item()) + 1.0) * 0.5) * (tile_size - 1))
                py = int(((float(pts_uv[r_idx, 1].item()) + 1.0) * 0.5) * (tile_size - 1))
                if 2 <= px < tile_size - 2 and 2 <= py < tile_size - 2:
                    tile[0, py - 2 : py + 3, px - 2 : px + 3] = 1.0
                    tile[1, py - 2 : py + 3, px - 2 : px + 3] = 0.85
                    tile[2, py - 2 : py + 3, px - 2 : px + 3] = 0.1
            tiles.append(tile)
        return torch.cat(tiles, dim=2)

    @classmethod
    def build_cvha_cross_plane_affinity(
        cls,
        self_attn: Tensor,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Visualize CVHA self-attention from peak HW cell onto HW, DH, and WD."""
        peak_hw = int(planes["hw"][0].detach().norm(dim=-1).argmax().item())
        attn_vec = self_attn[0, :, peak_hw, :].detach().float().cpu().mean(dim=0)
        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        splits = torch.split(attn_vec, counts)

        tiles: list[Tensor] = []
        for idx, plane in enumerate(cls.PLANE_ORDER):
            h_p, w_p = plane_shapes[plane]
            m = splits[idx].reshape(h_p, w_p)
            m_norm = (m - m.min()) / max(float((m.max() - m.min()).item()), 1e-6)
            tiles.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(m_norm), tile_size, mode="nearest"))
        return torch.cat(tiles, dim=2)

    def render(
        self,
        self_attn: Tensor,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
    ) -> Tensor:
        """Render default CVHA cross-plane affinity panel."""
        return self.build_cvha_cross_plane_affinity(self_attn, planes, plane_shapes, tile_size=self.tile_size)
