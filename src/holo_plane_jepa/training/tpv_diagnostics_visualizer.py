"""Comprehensive TPV-JEPA debugging visualizations and diagnostics for TensorBoard."""

import math

import torch
import torch.nn.functional as F

from holo_plane_jepa.training.representation_visualizer import RepresentationVisualizer


class TpvDiagnosticsVisualizer:
    """Computes joint/per-plane PCA, L2 energy, K-Means, 3D slices, RankMe, and ICA/CVHA maps."""

    PLANE_ORDER = ("hw", "dh", "wd")
    KMEANS_PALETTE = torch.tensor(
        [
            [0.90, 0.25, 0.20],
            [0.20, 0.65, 0.90],
            [0.25, 0.80, 0.35],
            [0.95, 0.75, 0.15],
            [0.70, 0.30, 0.85],
            [0.15, 0.80, 0.75],
            [0.95, 0.45, 0.15],
            [0.85, 0.85, 0.85],
        ],
        dtype=torch.float32,
    )

    @staticmethod
    def _percentile_rgb(
        tokens: torch.Tensor,
        mean: torch.Tensor,
        basis: torch.Tensor,
        q_low: float = 0.02,
        q_high: float = 0.98,
    ) -> torch.Tensor:
        """Project ``(N, D)`` tokens onto 3D PCA basis with 2nd-98th percentile clipping."""
        proj = (tokens.detach().float() - mean) @ basis  # (N, 3)
        if proj.shape[0] >= 4:
            lo = torch.quantile(proj, q_low, dim=0, keepdim=True)  # (1, 3)
            hi = torch.quantile(proj, q_high, dim=0, keepdim=True)  # (1, 3)
        else:
            lo = proj.min(dim=0, keepdim=True).values
            hi = proj.max(dim=0, keepdim=True).values
        span = torch.clamp(hi - lo, min=1e-6)
        return torch.clamp((proj - lo) / span, 0.0, 1.0)  # (N, 3)

    @classmethod
    def build_joint_vs_per_plane_pca(
        cls,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build 2x3 panel: Row 1 = Joint PCA [HW;DH;WD] (2-98% clip), Row 2 = Per-plane PCA."""
        joint_tokens = torch.cat(
            [planes[p][0].detach().float().cpu() for p in cls.PLANE_ORDER], dim=0
        )  # (N_tpv, D)
        j_mean, j_basis, _, _ = RepresentationVisualizer._fit_pca_basis(joint_tokens)

        row_joint: list[torch.Tensor] = []
        row_indep: list[torch.Tensor] = []
        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            tok = planes[plane][0].detach().float().cpu()  # (N_p, D)

            j_rgb = cls._percentile_rgb(tok, j_mean, j_basis).reshape(h_p, w_p, 3).permute(2, 0, 1)
            row_joint.append(RepresentationVisualizer._resize_tile(j_rgb, tile_size, mode="nearest"))

            p_mean, p_basis, _, _ = RepresentationVisualizer._fit_pca_basis(tok)
            p_rgb = cls._percentile_rgb(tok, p_mean, p_basis).reshape(h_p, w_p, 3).permute(2, 0, 1)
            row_indep.append(RepresentationVisualizer._resize_tile(p_rgb, tile_size, mode="nearest"))

        return torch.cat([torch.cat(row_joint, dim=2), torch.cat(row_indep, dim=2)], dim=1)

    @classmethod
    def build_l2_norm_and_query_cos_panel(
        cls,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build 2x3 panel: Row 1 = ||f||_2 energy maps, Row 2 = Click-to-query cosine sim from peak HW."""
        hw_tok = planes["hw"][0].detach().float().cpu()  # (N_hw, D)
        peak_idx = int(hw_tok.norm(dim=-1).argmax().item())
        query_vec = hw_tok[peak_idx : peak_idx + 1]  # (1, D)
        h_hw, w_hw = plane_shapes["hw"]
        q_y, q_x = divmod(peak_idx, w_hw)

        row_norm: list[torch.Tensor] = []
        row_cos: list[torch.Tensor] = []
        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            tok = planes[plane][0].detach().float().cpu()
            norms = tok.norm(dim=-1).reshape(h_p, w_p)
            n_norm = (norms - norms.min()) / max(float((norms.max() - norms.min()).item()), 1e-6)
            row_norm.append(
                RepresentationVisualizer._resize_tile(RepresentationVisualizer._heatmap_rgb(n_norm), tile_size)
            )

            cos_map = ((F.cosine_similarity(tok, query_vec, dim=-1) + 1.0) * 0.5).reshape(h_p, w_p)
            cos_tile = RepresentationVisualizer._resize_tile(
                RepresentationVisualizer._heatmap_rgb(cos_map), tile_size
            )
            if plane == "hw":
                # Mark the queried (h_0, w_0) cell with a white crosshair dot.
                cy = min(tile_size - 3, max(2, int((q_y + 0.5) * tile_size / h_hw)))
                cx = min(tile_size - 3, max(2, int((q_x + 0.5) * tile_size / w_hw)))
                cos_tile[:, cy - 2 : cy + 3, cx - 2 : cx + 3] = 1.0
            row_cos.append(cos_tile)

        return torch.cat([torch.cat(row_norm, dim=2), torch.cat(row_cos, dim=2)], dim=1)

    @classmethod
    def build_kmeans_panel(
        cls,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        num_clusters: int = 8,
        iters: int = 10,
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Cluster joint [HW; DH; WD] tokens into k=8 discrete colors with no labels."""
        tokens = torch.cat([planes[p][0].detach().float().cpu() for p in cls.PLANE_ORDER], dim=0)
        tokens_norm = F.normalize(tokens, dim=-1)  # (N_tpv, D)
        n_tok = tokens_norm.shape[0]
        k = min(num_clusters, n_tok)
        step = max(1, n_tok // k)
        centroids = tokens_norm[::step][:k].clone()  # (k, D)

        for _ in range(iters):
            sims = tokens_norm @ centroids.T  # (N_tpv, k)
            assign = sims.argmax(dim=-1)  # (N_tpv,)
            for c_idx in range(k):
                mask = assign == c_idx
                if mask.any():
                    centroids[c_idx] = F.normalize(tokens_norm[mask].mean(dim=0), dim=-1)

        assign = (tokens_norm @ centroids.T).argmax(dim=-1)  # (N_tpv,)
        colors = cls.KMEANS_PALETTE[assign % cls.KMEANS_PALETTE.shape[0]]  # (N_tpv, 3)

        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        splits = torch.split(colors, counts)
        tiles = [
            RepresentationVisualizer._resize_tile(
                splits[i].reshape(plane_shapes[p][0], plane_shapes[p][1], 3).permute(2, 0, 1),
                tile_size,
                mode="nearest",
            )
            for i, p in enumerate(cls.PLANE_ORDER)
        ]
        return torch.cat(tiles, dim=2)  # (3, tile_size, 3 * tile_size)

    @classmethod
    def build_volumetric_z_slices_panel(
        cls,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Materialize V[h, w, d] = T_HW[h, w] + T_DH[d, h] + T_WD[w, d] and render 4 Z-slices."""
        h_hw, w_hw = plane_shapes["hw"]
        d_dh, h_dh = plane_shapes["dh"]
        w_wd, d_wd = plane_shapes["wd"]
        hw = planes["hw"][0].detach().float().cpu().reshape(h_hw, w_hw, -1)  # (H, W, D)
        dh = planes["dh"][0].detach().float().cpu().reshape(d_dh, h_dh, -1)  # (Z, H, D)
        wd = planes["wd"][0].detach().float().cpu().reshape(w_wd, d_wd, -1)  # (W, Z, D)

        # V[h, w, z] = hw[h, w] + dh[z, h] + wd[w, z] -> (H, W, Z, D)
        vol = hw.unsqueeze(2) + dh.permute(1, 0, 2).unsqueeze(1) + wd.permute(0, 1, 2).unsqueeze(0)
        vol_norm = vol.norm(dim=-1)  # (H, W, Z)
        z_dim = vol_norm.shape[2]
        z_indices = sorted({0, z_dim // 3, (2 * z_dim) // 3, max(0, z_dim - 1)})
        while len(z_indices) < 4:
            z_indices.append(z_indices[-1])

        lo, hi = float(vol_norm.min()), float(vol_norm.max())
        span = max(hi - lo, 1e-6)
        slice_tiles = [
            RepresentationVisualizer._resize_tile(
                RepresentationVisualizer._heatmap_rgb((vol_norm[:, :, z] - lo) / span),
                tile_size,
            )
            for z in z_indices[:4]
        ]
        return torch.cat(slice_tiles, dim=2)  # (3, tile_size, 4 * tile_size)

    @classmethod
    def build_svd_spectrum_panel(
        cls,
        planes: dict[str, torch.Tensor],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Render normalized log(sigma_i) singular value spectrum curves for HW, DH, WD."""
        h_out, w_out = tile_size, tile_size * 3
        canvas = torch.full((3, h_out, w_out), 0.08)
        plane_colors = (
            torch.tensor([0.25, 0.70, 0.95]),  # HW cyan
            torch.tensor([0.35, 0.90, 0.45]),  # DH green
            torch.tensor([0.95, 0.55, 0.25]),  # WD orange
        )
        for p_idx, plane in enumerate(cls.PLANE_ORDER):
            flat = planes[plane].detach().float().cpu().reshape(-1, planes[plane].shape[-1])
            flat = flat - flat.mean(dim=0, keepdim=True)
            _, s, _ = torch.linalg.svd(flat, full_matrices=False)
            log_s = torch.log10(s.clamp(min=1e-6))
            log_s = (log_s - log_s.min()) / max(float((log_s.max() - log_s.min()).item()), 1e-6)

            x_offset = p_idx * tile_size
            n_s = log_s.numel()
            for x in range(4, tile_size - 4):
                s_idx = min(n_s - 1, int((x - 4) * n_s / max(1, tile_size - 8)))
                y = int((1.0 - float(log_s[s_idx].item())) * (tile_size - 12)) + 6
                canvas[:, max(2, y - 1) : min(tile_size - 2, y + 2), x_offset + x] = plane_colors[p_idx].view(3, 1)
        return canvas

    @classmethod
    def build_batch_similarity_and_cos_err(
        cls,
        pred_planes: dict[str, torch.Tensor],
        target_planes: dict[str, torch.Tensor],
        target_indices: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Render 2x3 panel: Row 1 = 1 - cos(pred, tgt) error, Row 2 = B x B batch sim matrix."""
        row_err: list[torch.Tensor] = []
        row_sim: list[torch.Tensor] = []
        metrics: dict[str, float] = {}

        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            pred_sel, tgt_sel = RepresentationVisualizer._select_best_mode(
                pred_planes[plane].detach().float().cpu(),
                target_planes[plane].detach().float().cpu(),
            )
            # Row 1: 1 - cos(pred, target) spatial map on sample 0.
            cos_tok = 1.0 - F.cosine_similarity(pred_sel[0], tgt_sel[0], dim=-1)  # (N_tgt,)
            cos_tok = torch.clamp(cos_tok * 0.5, 0.0, 1.0)
            canvas = torch.zeros(h_p * w_p)
            canvas[target_indices[plane][0].detach().long().cpu()] = cos_tok
            row_err.append(
                RepresentationVisualizer._resize_tile(
                    RepresentationVisualizer._heatmap_rgb(canvas.reshape(h_p, w_p)), tile_size
                )
            )

            # Row 2: B x B batch similarity matrix S[i, j] = cos(mean_pred_i, mean_tgt_j).
            p_vec = F.normalize(pred_sel.mean(dim=1), dim=-1)  # (B, D)
            t_vec = F.normalize(tgt_sel.mean(dim=1), dim=-1)  # (B, D)
            sim_mat = (p_vec @ t_vec.T + 1.0) * 0.5  # (B, B) in [0, 1]
            row_sim.append(
                RepresentationVisualizer._resize_tile(
                    RepresentationVisualizer._heatmap_rgb(sim_mat), tile_size, mode="nearest"
                )
            )

            b = sim_mat.shape[0]
            raw_mat = p_vec @ t_vec.T
            diag_cos = float(raw_mat.diag().mean().item())
            if b > 1:
                off_mask = ~torch.eye(b, dtype=torch.bool)
                off_cos = float(raw_mat[off_mask].mean().item())
                top1 = float((raw_mat.argmax(dim=1) == torch.arange(b)).float().mean().item())
            else:
                off_cos = diag_cos
                top1 = 1.0
            metrics[f"diag/diag_cos_{plane}"] = diag_cos
            metrics[f"diag/off_diag_cos_{plane}"] = off_cos
            metrics[f"diag/eval_top1_{plane}"] = top1

        panel = torch.cat([torch.cat(row_err, dim=2), torch.cat(row_sim, dim=2)], dim=1)
        return panel, metrics

    @classmethod
    def build_ica_ref_points_panel(
        cls,
        images: torch.Tensor,
        view_lifter: torch.nn.Module,
        planes: dict[str, torch.Tensor],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Project peak HW cell's N_ref 3D pillar points onto Cam 0/1/2 RGB images."""
        uv, valid = view_lifter._project_to_cameras()  # (N_cam, N_tpv, R, 2), (N_cam, N_tpv, R)
        peak_hw = int(planes["hw"][0].detach().norm(dim=-1).argmax().item())
        sample_imgs = images[0].detach().float().cpu()  # (N_cam, C, H, W)
        n_cam = min(3, sample_imgs.shape[0])

        tiles: list[torch.Tensor] = []
        for c_idx in range(n_cam):
            img = sample_imgs[c_idx]
            if img.shape[0] == 1:
                img = img.expand(3, -1, -1)
            elif img.shape[0] > 3:
                img = img[:3]
            lo, hi = float(img.min()), float(img.max())
            if lo < 0.0 or hi > 1.0:
                img = (img - lo) / max(hi - lo, 1e-6)
            tile = RepresentationVisualizer._resize_tile(img, tile_size, mode="bilinear")

            pts_uv = uv[c_idx, peak_hw].detach().cpu()  # (R, 2) in [-1, 1]
            pts_valid = valid[c_idx, peak_hw].detach().cpu()  # (R,)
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
        return torch.cat(tiles, dim=2)  # (3, tile_size, n_cam * tile_size)

    @classmethod
    def build_cvha_cross_plane_affinity(
        cls,
        self_attn: torch.Tensor,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Visualize CVHA self-attention from peak HW cell (h_0, w_0) onto HW, DH, WD."""
        peak_hw = int(planes["hw"][0].detach().norm(dim=-1).argmax().item())
        attn_vec = self_attn[0, :, peak_hw, :].detach().float().cpu().mean(dim=0)  # (N_tpv,)
        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        splits = torch.split(attn_vec, counts)

        tiles: list[torch.Tensor] = []
        for idx, plane in enumerate(cls.PLANE_ORDER):
            h_p, w_p = plane_shapes[plane]
            m = splits[idx].reshape(h_p, w_p)
            m_norm = (m - m.min()) / max(float((m.max() - m.min()).item()), 1e-6)
            tiles.append(
                RepresentationVisualizer._resize_tile(
                    RepresentationVisualizer._heatmap_rgb(m_norm), tile_size, mode="nearest"
                )
            )
        return torch.cat(tiles, dim=2)  # (3, tile_size, 3 * tile_size)

    @classmethod
    def compute_tpv_diagnostics(
        cls,
        planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
    ) -> dict[str, float]:
        """Compute BEV laziness shares, height-axis D variance ratio, batch vs spatial std, RankMe."""
        metrics: dict[str, float] = {}
        norms: dict[str, float] = {}
        vars_: dict[str, float] = {}

        for plane in cls.PLANE_ORDER:
            feat = planes[plane].detach().float()  # (B, N_p, D)
            mean_norm = float(feat.norm(dim=-1).mean().item())
            norms[plane] = mean_norm
            metrics[f"diag/l2_norm_mean_{plane}"] = mean_norm

            # Spatial vs batch variance decomposition.
            batch_std = float(feat.std(dim=0, unbiased=False).mean().item())
            spatial_std = float(feat.std(dim=1, unbiased=False).mean().item())
            vars_[plane] = spatial_std ** 2
            metrics[f"diag/batch_std_{plane}"] = batch_std
            metrics[f"diag/spatial_std_{plane}"] = spatial_std
            metrics[f"diag/batch_to_spatial_{plane}"] = batch_std / max(spatial_std, 1e-6)

            _, _, _, eff_rank = RepresentationVisualizer._fit_pca_basis(feat.reshape(-1, feat.shape[-1]))
            metrics[f"diag/rankme_{plane}"] = eff_rank

        total_norm = max(sum(norms.values()), 1e-8)
        total_var = max(sum(vars_.values()), 1e-8)
        for plane in cls.PLANE_ORDER:
            metrics[f"diag/norm_share_{plane}"] = norms[plane] / total_norm
            metrics[f"diag/var_share_{plane}"] = vars_[plane] / total_var

        # Height-axis (D) variance ratio on DH (Z, H, C) and WD (W, Z, C).
        z_dh, h_dh = plane_shapes["dh"]
        dh_grid = planes["dh"][0].detach().float().reshape(z_dh, h_dh, -1)
        std_d_dh = float(dh_grid.std(dim=0, unbiased=False).mean().item()) if z_dh > 1 else 0.0
        std_h_dh = float(dh_grid.std(dim=1, unbiased=False).mean().item()) if h_dh > 1 else 1e-6
        metrics["diag/height_var_ratio_dh"] = std_d_dh / max(std_h_dh, 1e-6)

        w_wd, z_wd = plane_shapes["wd"]
        wd_grid = planes["wd"][0].detach().float().reshape(w_wd, z_wd, -1)
        std_d_wd = float(wd_grid.std(dim=1, unbiased=False).mean().item()) if z_wd > 1 else 0.0
        std_w_wd = float(wd_grid.std(dim=0, unbiased=False).mean().item()) if w_wd > 1 else 1e-6
        metrics["diag/height_var_ratio_wd"] = std_d_wd / max(std_w_wd, 1e-6)
        return metrics
