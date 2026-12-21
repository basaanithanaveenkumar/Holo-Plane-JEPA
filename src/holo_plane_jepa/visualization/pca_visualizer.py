"""PCA-RGB and prediction-error visualization panels for TPV-JEPA latent spaces."""

import torch
import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer
from holo_plane_jepa.core.registries import VISUALIZERS
from holo_plane_jepa.visualization.image_canvas import ImageCanvas


@VISUALIZERS.register()
class PcaVisualizer(BaseVisualizer):
    """Renders original-vs-lifted and target-vs-predicted PCA-RGB panels across HW/DH/WD."""

    PLANE_ORDER = ("hw", "dh", "wd")

    def __init__(self, tile_size: int = 96) -> None:
        self.tile_size = tile_size

    @classmethod
    def build_original_vs_lifted_panel(
        cls,
        images: Tensor,
        lifted_planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 2x3 panel: Row 1 = Reference Cameras, Row 2 = Lifted TPV PCA-RGB."""
        cam_tiles = ImageCanvas.get_camera_tiles(images, tile_size, num_cams=3)
        lifted_tiles: list[Tensor] = []
        for plane in cls.PLANE_ORDER:
            feats = lifted_planes[plane].detach().float().cpu()  # (B, N_p, D)
            h_p, w_p = plane_shapes[plane]
            mean, basis, _, _ = ImageCanvas.fit_pca_basis(feats.reshape(-1, feats.shape[-1]))
            rgb_tokens, _, _ = ImageCanvas.project_to_rgb(feats[0], mean, basis)
            grid = rgb_tokens.reshape(h_p, w_p, 3).permute(2, 0, 1)  # (3, H_p, W_p)
            lifted_tiles.append(ImageCanvas.resize_tile(grid, tile_size, mode="nearest"))
        return ImageCanvas.pack_grid([cam_tiles, lifted_tiles])

    @classmethod
    def build_target_vs_predicted_panel(
        cls,
        images: Tensor,
        target_planes: dict[str, Tensor],
        pred_planes: dict[str, Tensor],
        target_indices: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 4x3 panel: Ref Cams, Target PCA, Predicted PCA, |Pred - Target|."""
        cam_tiles = ImageCanvas.get_camera_tiles(images, tile_size, num_cams=3)
        tgt_tiles, pred_tiles, err_tiles = [], [], []

        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            n_p = h_p * w_p
            pred_sel, tgt_sel = ImageCanvas.select_best_mode(
                pred_planes[plane].detach().float().cpu(),
                target_planes[plane].detach().float().cpu(),
            )
            idx0 = target_indices[plane][0].detach().long().cpu()
            tgt0, pred0 = tgt_sel[0], pred_sel[0]

            joint = torch.cat([tgt_sel.reshape(-1, tgt0.shape[-1]), pred_sel.reshape(-1, pred0.shape[-1])], dim=0)
            mean, basis, _, _ = ImageCanvas.fit_pca_basis(joint)
            _, min_v, max_v = ImageCanvas.project_to_rgb(torch.cat([tgt0, pred0], dim=0), mean, basis)
            tgt_rgb, _, _ = ImageCanvas.project_to_rgb(tgt0, mean, basis, min_v, max_v)
            pred_rgb, _, _ = ImageCanvas.project_to_rgb(pred0, mean, basis, min_v, max_v)

            tgt_canvas = torch.full((n_p, 3), 0.12)
            pred_canvas = torch.full((n_p, 3), 0.12)
            tgt_canvas[idx0], pred_canvas[idx0] = tgt_rgb, pred_rgb

            err_tok = (pred0 - tgt0).norm(dim=-1)
            err_canvas = torch.zeros(n_p)
            err_canvas[idx0] = err_tok / max(float(err_tok.max().item()), 1e-6)

            tgt_tiles.append(ImageCanvas.resize_tile(tgt_canvas.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
            pred_tiles.append(ImageCanvas.resize_tile(pred_canvas.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
            err_tiles.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(err_canvas.reshape(h_p, w_p)), tile_size))

        return ImageCanvas.pack_grid([cam_tiles, tgt_tiles, pred_tiles, err_tiles])

    @classmethod
    def compute_representation_metrics(
        cls,
        lifted_planes: dict[str, Tensor],
        pred_planes: dict[str, Tensor],
        target_planes: dict[str, Tensor],
    ) -> dict[str, float]:
        """Compute PCA variance, effective rank, std, cosine sim, and L2 error per plane."""
        metrics: dict[str, float] = {}
        for plane in cls.PLANE_ORDER:
            lifted = lifted_planes[plane].detach().float()
            _, _, var_ratio, eff_rank = ImageCanvas.fit_pca_basis(lifted.reshape(-1, lifted.shape[-1]))
            metrics[f"repr/lifted_std_{plane}"] = float(lifted.std(dim=0).mean().item())
            metrics[f"repr/lifted_eff_rank_{plane}"] = eff_rank
            metrics[f"repr/lifted_pca_var3_{plane}"] = float(var_ratio.sum().item())

            pred_sel, tgt_sel = ImageCanvas.select_best_mode(
                pred_planes[plane].detach().float(),
                target_planes[plane].detach().float(),
            )
            metrics[f"repr/pred_std_{plane}"] = float(pred_sel.std(dim=0).mean().item())
            metrics[f"repr/pred_tgt_cos_{plane}"] = float(F.cosine_similarity(pred_sel, tgt_sel, dim=-1).mean().item())
            metrics[f"repr/pred_tgt_l2_{plane}"] = float((pred_sel - tgt_sel).pow(2).mean().sqrt().item())
        return metrics

    def render(
        self,
        images: Tensor,
        lifted_planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
    ) -> Tensor:
        """Render the default original-vs-lifted PCA comparison panel."""
        return self.build_original_vs_lifted_panel(
            images=images,
            lifted_planes=lifted_planes,
            plane_shapes=plane_shapes,
            tile_size=self.tile_size,
        )
