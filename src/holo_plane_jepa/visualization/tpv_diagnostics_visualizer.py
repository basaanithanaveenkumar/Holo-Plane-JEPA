"""Comprehensive TPV-JEPA debugging visualizations (PCA, energy, K-Means, Z-slices, SVD)."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holo_plane_jepa.core.base.base_visualizer import BaseVisualizer
from holo_plane_jepa.core.registries import VISUALIZERS
from holo_plane_jepa.visualization.image_canvas import ImageCanvas
from holo_plane_jepa.visualization.tpv_affinity_visualizer import TpvAffinityVisualizer


@VISUALIZERS.register()
class TpvDiagnosticsVisualizer(BaseVisualizer):
    """Renders joint/per-plane PCA, L2 energy, K-Means, 3D slices, SVD, and TPV metrics."""

    PLANE_ORDER = ("hw", "dh", "wd")
    KMEANS_PALETTE = (
        (0.90, 0.25, 0.20),
        (0.20, 0.65, 0.90),
        (0.25, 0.80, 0.35),
        (0.95, 0.75, 0.15),
        (0.70, 0.30, 0.85),
        (0.15, 0.80, 0.75),
        (0.95, 0.45, 0.15),
        (0.85, 0.85, 0.85),
    )

    def __init__(self, tile_size: int = 96) -> None:
        self.tile_size = tile_size

    @classmethod
    def build_joint_vs_per_plane_pca(
        cls,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 2x3 panel: Row 1 = Joint PCA [HW;DH;WD] (2-98% clip), Row 2 = Per-plane PCA."""
        joint = torch.cat([planes[p][0].detach().float().cpu() for p in cls.PLANE_ORDER], dim=0)
        j_mean, j_basis, _, _ = ImageCanvas.fit_pca_basis(joint)
        row_joint, row_indep = [], []
        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            tok = planes[plane][0].detach().float().cpu()
            j_rgb, _, _ = ImageCanvas.project_to_rgb(tok, j_mean, j_basis, percentile_clip=True)
            row_joint.append(ImageCanvas.resize_tile(j_rgb.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
            p_mean, p_basis, _, _ = ImageCanvas.fit_pca_basis(tok)
            p_rgb, _, _ = ImageCanvas.project_to_rgb(tok, p_mean, p_basis, percentile_clip=True)
            row_indep.append(ImageCanvas.resize_tile(p_rgb.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
        return torch.cat([torch.cat(row_joint, dim=2), torch.cat(row_indep, dim=2)], dim=1)

    @classmethod
    def build_l2_norm_and_query_cos_panel(
        cls,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Build 2x3 panel: Row 1 = ||f||_2 energy, Row 2 = cosine similarity from peak HW cell."""
        hw_tok = planes["hw"][0].detach().float().cpu()
        peak_idx = int(hw_tok.norm(dim=-1).argmax().item())
        query_vec = hw_tok[peak_idx : peak_idx + 1]
        h_hw, w_hw = plane_shapes["hw"]
        q_y, q_x = divmod(peak_idx, w_hw)

        row_norm, row_cos = [], []
        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            tok = planes[plane][0].detach().float().cpu()
            norms = tok.norm(dim=-1).reshape(h_p, w_p)
            n_norm = (norms - norms.min()) / max(float((norms.max() - norms.min()).item()), 1e-6)
            row_norm.append(ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(n_norm), tile_size))
            cos_map = ((F.cosine_similarity(tok, query_vec, dim=-1) + 1.0) * 0.5).reshape(h_p, w_p)
            cos_tile = ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb(cos_map), tile_size)
            if plane == "hw":
                cy = min(tile_size - 3, max(2, int((q_y + 0.5) * tile_size / h_hw)))
                cx = min(tile_size - 3, max(2, int((q_x + 0.5) * tile_size / w_hw)))
                cos_tile[:, cy - 2 : cy + 3, cx - 2 : cx + 3] = 1.0
            row_cos.append(cos_tile)
        return torch.cat([torch.cat(row_norm, dim=2), torch.cat(row_cos, dim=2)], dim=1)

    @classmethod
    def build_kmeans_panel(
        cls,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        num_clusters: int = 8,
        iters: int = 10,
        tile_size: int = 96,
    ) -> Tensor:
        """Cluster joint [HW; DH; WD] tokens into ``num_clusters`` discrete colors."""
        tokens = torch.cat([planes[p][0].detach().float().cpu() for p in cls.PLANE_ORDER], dim=0)
        tokens_norm = F.normalize(tokens, dim=-1)
        k = min(num_clusters, tokens_norm.shape[0])
        centroids = tokens_norm[:: max(1, tokens_norm.shape[0] // k)][:k].clone()
        for _ in range(iters):
            assign = (tokens_norm @ centroids.T).argmax(dim=-1)
            for c_idx in range(k):
                mask = assign == c_idx
                if mask.any():
                    centroids[c_idx] = F.normalize(tokens_norm[mask].mean(dim=0), dim=-1)
        assign = (tokens_norm @ centroids.T).argmax(dim=-1)
        palette = torch.tensor(cls.KMEANS_PALETTE, dtype=torch.float32)
        colors = palette[assign % palette.shape[0]]
        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        splits = torch.split(colors, counts)
        tiles = [
            ImageCanvas.resize_tile(
                splits[i].reshape(plane_shapes[p][0], plane_shapes[p][1], 3).permute(2, 0, 1),
                tile_size,
            )
            for i, p in enumerate(cls.PLANE_ORDER)
        ]
        return torch.cat(tiles, dim=2)

    @classmethod
    def build_volumetric_z_slices_panel(
        cls,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Materialize V[h, w, z] = HW[h, w] + DH[z, h] + WD[w, z] and render 4 Z-slices."""
        hw = planes["hw"][0].detach().float().cpu().reshape(*plane_shapes["hw"], -1)
        dh = planes["dh"][0].detach().float().cpu().reshape(*plane_shapes["dh"], -1)
        wd = planes["wd"][0].detach().float().cpu().reshape(*plane_shapes["wd"], -1)
        vol = hw.unsqueeze(2) + dh.permute(1, 0, 2).unsqueeze(1) + wd.unsqueeze(0)
        vol_norm = vol.norm(dim=-1)
        z_dim = vol_norm.shape[2]
        z_indices = sorted({0, z_dim // 3, (2 * z_dim) // 3, max(0, z_dim - 1)})
        while len(z_indices) < 4:
            z_indices.append(z_indices[-1])
        lo, hi = float(vol_norm.min()), float(vol_norm.max())
        span = max(hi - lo, 1e-6)
        tiles = [ImageCanvas.resize_tile(ImageCanvas.heatmap_rgb((vol_norm[:, :, z] - lo) / span), tile_size) for z in z_indices[:4]]
        return torch.cat(tiles, dim=2)

    @classmethod
    def build_svd_spectrum_panel(cls, planes: dict[str, Tensor], tile_size: int = 96) -> Tensor:
        """Render normalized log(sigma_i) singular value spectrum curves for HW, DH, WD."""
        canvas = torch.full((3, tile_size, tile_size * 3), 0.08)
        colors = (torch.tensor([0.25, 0.70, 0.95]), torch.tensor([0.35, 0.90, 0.45]), torch.tensor([0.95, 0.55, 0.25]))
        for p_idx, plane in enumerate(cls.PLANE_ORDER):
            flat = planes[plane].detach().float().cpu().reshape(-1, planes[plane].shape[-1])
            _, s, _ = torch.linalg.svd(flat - flat.mean(dim=0, keepdim=True), full_matrices=False)
            log_s = torch.log10(s.clamp(min=1e-6))
            log_s = (log_s - log_s.min()) / max(float((log_s.max() - log_s.min()).item()), 1e-6)
            x_off, n_s = p_idx * tile_size, log_s.numel()
            for x in range(4, tile_size - 4):
                s_idx = min(n_s - 1, int((x - 4) * n_s / max(1, tile_size - 8)))
                y = int((1.0 - float(log_s[s_idx].item())) * (tile_size - 12)) + 6
                canvas[:, max(2, y - 1) : min(tile_size - 2, y + 2), x_off + x] = colors[p_idx].view(3, 1)
        return canvas

    @classmethod
    def build_batch_similarity_and_cos_err(
        cls,
        pred_planes: dict[str, Tensor],
        target_planes: dict[str, Tensor],
        target_indices: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> tuple[Tensor, dict[str, float]]:
        """Delegate batch similarity and cosine-error rendering to TpvAffinityVisualizer."""
        return TpvAffinityVisualizer.build_batch_similarity_and_cos_err(
            pred_planes, target_planes, target_indices, plane_shapes, tile_size=tile_size
        )

    @classmethod
    def build_ica_ref_points_panel(
        cls,
        images: Tensor,
        view_lifter: nn.Module,
        planes: dict[str, Tensor],
        tile_size: int = 96,
    ) -> Tensor:
        """Delegate ICA pillar projection rendering to TpvAffinityVisualizer."""
        return TpvAffinityVisualizer.build_ica_ref_points_panel(images, view_lifter, planes, tile_size=tile_size)

    @classmethod
    def build_cvha_cross_plane_affinity(
        cls,
        self_attn: Tensor,
        planes: dict[str, Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> Tensor:
        """Delegate CVHA cross-plane affinity rendering to TpvAffinityVisualizer."""
        return TpvAffinityVisualizer.build_cvha_cross_plane_affinity(self_attn, planes, plane_shapes, tile_size=tile_size)

    @classmethod
    def compute_tpv_diagnostics(cls, planes: dict[str, Tensor], plane_shapes: dict[str, tuple[int, int]]) -> dict[str, float]:
        """Compute BEV laziness shares, height-axis D variance ratio, batch/spatial std, RankMe."""
        metrics, norms, vars_ = {}, {}, {}
        for plane in cls.PLANE_ORDER:
            feat = planes[plane].detach().float()
            norms[plane] = float(feat.norm(dim=-1).mean().item())
            metrics[f"diag/l2_norm_mean_{plane}"] = norms[plane]
            batch_std = float(feat.std(dim=0, unbiased=False).mean().item())
            spatial_std = float(feat.std(dim=1, unbiased=False).mean().item())
            vars_[plane] = spatial_std**2
            metrics[f"diag/batch_std_{plane}"] = batch_std
            metrics[f"diag/spatial_std_{plane}"] = spatial_std
            metrics[f"diag/batch_to_spatial_{plane}"] = batch_std / max(spatial_std, 1e-6)
            _, _, _, eff_rank = ImageCanvas.fit_pca_basis(feat.reshape(-1, feat.shape[-1]))
            metrics[f"diag/rankme_{plane}"] = eff_rank

        tot_n, tot_v = max(sum(norms.values()), 1e-8), max(sum(vars_.values()), 1e-8)
        for plane in cls.PLANE_ORDER:
            metrics[f"diag/norm_share_{plane}"] = norms[plane] / tot_n
            metrics[f"diag/var_share_{plane}"] = vars_[plane] / tot_v

        z_dh, h_dh = plane_shapes["dh"]
        dh_g = planes["dh"][0].detach().float().reshape(z_dh, h_dh, -1)
        metrics["diag/height_var_ratio_dh"] = (float(dh_g.std(dim=0, unbiased=False).mean().item()) if z_dh > 1 else 0.0) / max(float(dh_g.std(dim=1, unbiased=False).mean().item()) if h_dh > 1 else 1e-6, 1e-6)
        w_wd, z_wd = plane_shapes["wd"]
        wd_g = planes["wd"][0].detach().float().reshape(w_wd, z_wd, -1)
        metrics["diag/height_var_ratio_wd"] = (float(wd_g.std(dim=1, unbiased=False).mean().item()) if z_wd > 1 else 0.0) / max(float(wd_g.std(dim=0, unbiased=False).mean().item()) if w_wd > 1 else 1e-6, 1e-6)
        return metrics

    def render(self, planes: dict[str, Tensor], plane_shapes: dict[str, tuple[int, int]]) -> Tensor:
        """Render default joint vs per-plane PCA diagnostic panel."""
        return self.build_joint_vs_per_plane_pca(planes, plane_shapes, tile_size=self.tile_size)
