"""Shared pure-PyTorch image tiling, PCA-RGB projection, and colormap primitives.

Used by visualization/pca_visualizer.py, attention_visualizer.py, and tpv_diagnostics_visualizer.py.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor


class ImageCanvas:
    """Stateless tensor canvas utilities for PCA-RGB, heatmaps, borders, and grid packing."""

    @staticmethod
    def select_best_mode(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """Collapse optional mode dim ``(B, M, N, D)`` by picking lowest-MSE mode per sample."""
        if pred.ndim == 4:
            tgt_exp = target if target.ndim == 4 else target.unsqueeze(1).expand_as(pred)
            dists = (pred - tgt_exp).pow(2).mean(dim=(2, 3))  # (B, M)
            best_idx = dists.argmin(dim=1)  # (B,)
            batch_idx = torch.arange(pred.shape[0], device=pred.device)
            pred_sel = pred[batch_idx, best_idx]  # (B, N, D)
            tgt_sel = tgt_exp[batch_idx, best_idx] if tgt_exp.shape[1] == pred.shape[1] else tgt_exp[:, 0]
            return pred_sel, tgt_sel
        tgt_sel = target[:, 0] if target.ndim == 4 else target
        return pred, tgt_sel

    @staticmethod
    def fit_pca_basis(
        tokens: Tensor,
        num_components: int = 3,
    ) -> tuple[Tensor, Tensor, Tensor, float]:
        """Fit SVD PCA basis on ``(N, D)`` tokens; return mean, basis, var_ratio, eff_rank."""
        flat = tokens.detach().float().reshape(-1, tokens.shape[-1])  # (N, D)
        mean = flat.mean(dim=0, keepdim=True)  # (1, D)
        centered = flat - mean  # (N, D)
        if centered.shape[0] < 2 or centered.shape[1] < 1:
            basis = torch.eye(centered.shape[1], num_components, device=flat.device, dtype=flat.dtype)
            return mean, basis, torch.zeros(num_components, device=flat.device), 1.0

        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        s_sq = s.pow(2)
        total_var = float(s_sq.sum().item())
        if total_var <= 1e-12:
            basis = torch.eye(centered.shape[1], num_components, device=flat.device, dtype=flat.dtype)
            return mean, basis, torch.zeros(num_components, device=flat.device), 1.0

        k = min(num_components, vh.shape[0])
        basis = vh[:k].T  # (D, k)
        if k < num_components:
            pad = torch.zeros(vh.shape[1], num_components - k, device=flat.device, dtype=flat.dtype)
            basis = torch.cat([basis, pad], dim=1)  # (D, 3)

        var_ratio = s_sq[:num_components] / total_var
        if var_ratio.numel() < num_components:
            var_ratio = F.pad(var_ratio, (0, num_components - var_ratio.numel()))
        probs = s_sq / total_var
        probs = probs[probs > 1e-12]
        eff_rank = float(math.exp(-float((probs * probs.log()).sum().item())))
        return mean, basis, var_ratio, eff_rank

    @staticmethod
    def project_to_rgb(
        tokens: Tensor,
        mean: Tensor,
        basis: Tensor,
        min_vals: Tensor | None = None,
        max_vals: Tensor | None = None,
        percentile_clip: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project ``(N, D)`` tokens onto 3D PCA space and normalize to ``[0, 1]`` RGB."""
        proj = (tokens.detach().float() - mean) @ basis  # (N, 3)
        if min_vals is None or max_vals is None:
            if percentile_clip and proj.shape[0] > 4:
                min_vals = torch.quantile(proj, 0.02, dim=0, keepdim=True)
                max_vals = torch.quantile(proj, 0.98, dim=0, keepdim=True)
            else:
                min_vals = proj.min(dim=0, keepdim=True).values
                max_vals = proj.max(dim=0, keepdim=True).values
        span = torch.clamp(max_vals - min_vals, min=1e-6)
        rgb = torch.clamp((proj - min_vals) / span, 0.0, 1.0)  # (N, 3)
        return rgb, min_vals, max_vals

    @staticmethod
    def resize_tile(
        tile: Tensor,
        tile_size: int,
        mode: str = "nearest",
        border: int = 2,
    ) -> Tensor:
        """Resize a ``(3, H, W)`` tile to ``(3, tile_size, tile_size)`` with optional border."""
        resized = F.interpolate(
            tile.unsqueeze(0).float(),
            size=(tile_size, tile_size),
            mode=mode,
        ).squeeze(0)  # (3, tile_size, tile_size)
        if border > 0:
            resized[:, :border, :] = 0.15
            resized[:, -border:, :] = 0.15
            resized[:, :, :border] = 0.15
            resized[:, :, -border:] = 0.15
        return torch.clamp(resized, 0.0, 1.0)

    @staticmethod
    def heatmap_rgb(map_2d: Tensor) -> Tensor:
        """Map a normalized ``(H, W)`` tensor in ``[0, 1]`` to an RGB heatmap."""
        val = torch.clamp(map_2d, 0.0, 1.0)
        r = torch.clamp(1.5 * val, 0.0, 1.0)
        g = torch.clamp(1.5 * (1.0 - (val - 0.5).abs() * 2.0), 0.0, 1.0)
        b = torch.clamp(1.0 - 1.5 * val, 0.0, 1.0)
        return torch.stack([r, g, b], dim=0)  # (3, H, W)

    @staticmethod
    def viridis_rgb(map_2d: Tensor) -> Tensor:
        """Map normalized ``(H, W)`` values in ``[0, 1]`` to high-contrast plasma/viridis RGB."""
        v = torch.clamp(map_2d, 0.0, 1.0)
        r = torch.clamp(1.6 * v - 0.35, 0.0, 1.0)
        g = torch.clamp(1.3 * v.pow(1.4), 0.0, 1.0)
        b = torch.clamp(0.55 - 0.4 * v + 0.6 * (1.0 - (v - 0.35).abs() * 2.5), 0.0, 1.0)
        return torch.stack([r, g, b], dim=0)  # (3, H, W)

    @classmethod
    def get_camera_tiles(cls, images: Tensor, tile_size: int, num_cams: int = 3) -> list[Tensor]:
        """Extract normalized ``(3, tile_size, tile_size)`` reference camera tiles for sample 0."""
        sample_imgs = images[0].detach().float().cpu()  # (N_cam, C, H, W)
        n_cam = sample_imgs.shape[0]
        tiles: list[Tensor] = []
        for idx in range(num_cams):
            if idx < n_cam:
                img = sample_imgs[idx]
                if img.shape[0] == 1:
                    img = img.expand(3, -1, -1)
                elif img.shape[0] > 3:
                    img = img[:3]
                lo, hi = float(img.min()), float(img.max())
                if lo < 0.0 or hi > 1.0:
                    img = (img - lo) / max(hi - lo, 1e-6)
                tiles.append(cls.resize_tile(img, tile_size, mode="bilinear"))
            else:
                tiles.append(torch.full((3, tile_size, tile_size), 0.1))
        return tiles

    @staticmethod
    def pack_grid(rows: list[list[Tensor]], gap: int = 4) -> Tensor:
        """Assemble tile rows into one RGB grid separated by dark ``gap``-pixel gutters."""
        packed_rows: list[Tensor] = []
        for row in rows:
            if not row:
                continue
            h_t = row[0].shape[1]
            v_sep = torch.full((3, h_t, gap), 0.04)
            parts: list[Tensor] = []
            for idx, tile in enumerate(row):
                if idx > 0 and gap > 0:
                    parts.append(v_sep)
                parts.append(tile)
            packed_rows.append(torch.cat(parts, dim=2))

        w_total = packed_rows[0].shape[2]
        h_sep = torch.full((3, gap, w_total), 0.04)
        out_parts: list[Tensor] = []
        for idx, r_tensor in enumerate(packed_rows):
            if idx > 0 and gap > 0:
                out_parts.append(h_sep)
            out_parts.append(r_tensor)
        return torch.cat(out_parts, dim=1)
