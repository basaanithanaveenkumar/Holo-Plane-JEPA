"""PCA-RGB and error-heatmap visualization utilities for TPV-JEPA representation spaces."""

import math

import torch
import torch.nn.functional as F


class RepresentationVisualizer:
    """Computes PCA-RGB maps, visual comparison panels, and representation metrics."""

    PLANE_ORDER = ("hw", "dh", "wd")

    @staticmethod
    def _select_best_mode(
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse optional mode dimension (B, M, N_tgt, D) by picking closest mode to target."""
        if pred.ndim == 4:
            tgt_exp = target if target.ndim == 4 else target.unsqueeze(1).expand_as(pred)
            # Pick the mode with lowest MSE per sample so PCA compares best predicted vs target.
            dists = (pred - tgt_exp).pow(2).mean(dim=(2, 3))  # (B, M)
            best_idx = dists.argmin(dim=1)  # (B,)
            batch_idx = torch.arange(pred.shape[0], device=pred.device)
            pred_sel = pred[batch_idx, best_idx]  # (B, N_tgt, D)
            tgt_sel = tgt_exp[batch_idx, best_idx] if tgt_exp.shape[1] == pred.shape[1] else tgt_exp[:, 0]
            return pred_sel, tgt_sel
        tgt_sel = target[:, 0] if target.ndim == 4 else target
        return pred, tgt_sel

    @staticmethod
    def _fit_pca_basis(
        tokens: torch.Tensor,
        num_components: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Fit PCA basis via SVD on ``(N, D)`` tokens; return mean, basis, var_ratio, eff_rank."""
        flat = tokens.detach().float().reshape(-1, tokens.shape[-1])  # (N, D)
        mean = flat.mean(dim=0, keepdim=True)  # (1, D)
        centered = flat - mean  # (N, D)

        if centered.shape[0] < 2 or centered.shape[1] < 1:
            d = centered.shape[1]
            basis = torch.eye(d, num_components, device=flat.device, dtype=flat.dtype)
            return mean, basis, torch.zeros(num_components, device=flat.device), 1.0

        _, s, vh = torch.linalg.svd(centered, full_matrices=False)  # s: (K,), vh: (K, D)
        s_sq = s.pow(2)
        total_var = float(s_sq.sum().item())
        if total_var <= 1e-12:
            d = centered.shape[1]
            basis = torch.eye(d, num_components, device=flat.device, dtype=flat.dtype)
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
    def _project_to_rgb(
        tokens: torch.Tensor,
        mean: torch.Tensor,
        basis: torch.Tensor,
        min_vals: torch.Tensor | None = None,
        max_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``(N, D)`` tokens onto 3D PCA space and normalize to ``[0, 1]`` RGB."""
        proj = (tokens.detach().float() - mean) @ basis  # (N, 3)
        if min_vals is None or max_vals is None:
            min_vals = proj.min(dim=0, keepdim=True).values  # (1, 3)
            max_vals = proj.max(dim=0, keepdim=True).values  # (1, 3)
        span = torch.clamp(max_vals - min_vals, min=1e-6)
        rgb = torch.clamp((proj - min_vals) / span, 0.0, 1.0)  # (N, 3)
        return rgb, min_vals, max_vals

    @staticmethod
    def _resize_tile(tile: torch.Tensor, tile_size: int, mode: str = "nearest") -> torch.Tensor:
        """Resize a ``(3, H, W)`` tile to ``(3, tile_size, tile_size)`` with a 2px border."""
        resized = F.interpolate(
            tile.unsqueeze(0).float(),
            size=(tile_size, tile_size),
            mode=mode,
        ).squeeze(0)  # (3, tile_size, tile_size)
        # Add a thin 2px dark border so adjacent panels are visually separated in TensorBoard.
        resized[:, :2, :] = 0.15
        resized[:, -2:, :] = 0.15
        resized[:, :, :2] = 0.15
        resized[:, :, -2:] = 0.15
        return torch.clamp(resized, 0.0, 1.0)

    @staticmethod
    def _heatmap_rgb(err_map: torch.Tensor) -> torch.Tensor:
        """Map a normalized ``(H, W)`` error tensor in ``[0, 1]`` to a 3-channel RGB heatmap."""
        val = torch.clamp(err_map, 0.0, 1.0)
        r = torch.clamp(1.5 * val, 0.0, 1.0)
        g = torch.clamp(1.5 * (1.0 - (val - 0.5).abs() * 2.0), 0.0, 1.0)
        b = torch.clamp(1.0 - 1.5 * val, 0.0, 1.0)
        return torch.stack([r, g, b], dim=0)  # (3, H, W)

    @classmethod
    def build_original_vs_lifted_panel(
        cls,
        images: torch.Tensor,
        lifted_planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build a 2x3 comparison image: Row 1 = Original Cameras, Row 2 = Lifted TPV PCA-RGB."""
        sample_imgs = images[0].detach().float().cpu()  # (N_cam, C, H, W)
        n_cam = sample_imgs.shape[0]

        cam_tiles: list[torch.Tensor] = []
        for idx in range(3):
            if idx < n_cam:
                img = sample_imgs[idx]
                if img.shape[0] == 1:
                    img = img.expand(3, -1, -1)
                elif img.shape[0] > 3:
                    img = img[:3]
                lo, hi = float(img.min()), float(img.max())
                if lo < 0.0 or hi > 1.0:
                    img = (img - lo) / max(hi - lo, 1e-6)
                cam_tiles.append(cls._resize_tile(img, tile_size, mode="bilinear"))
            else:
                cam_tiles.append(torch.full((3, tile_size, tile_size), 0.1))

        lifted_tiles: list[torch.Tensor] = []
        for plane in cls.PLANE_ORDER:
            feats = lifted_planes[plane].detach().float().cpu()  # (B, N_p, D)
            h_p, w_p = plane_shapes[plane]
            mean, basis, _, _ = cls._fit_pca_basis(feats.reshape(-1, feats.shape[-1]))
            rgb_tokens, _, _ = cls._project_to_rgb(feats[0], mean, basis)  # (N_p, 3)
            grid = rgb_tokens.reshape(h_p, w_p, 3).permute(2, 0, 1)  # (3, H_p, W_p)
            lifted_tiles.append(cls._resize_tile(grid, tile_size, mode="nearest"))

        row1 = torch.cat(cam_tiles, dim=2)  # (3, tile_size, 3 * tile_size)
        row2 = torch.cat(lifted_tiles, dim=2)  # (3, tile_size, 3 * tile_size)
        return torch.cat([row1, row2], dim=1)  # (3, 2 * tile_size, 3 * tile_size)

    @classmethod
    def build_target_vs_predicted_panel(
        cls,
        target_planes: dict[str, torch.Tensor],
        pred_planes: dict[str, torch.Tensor],
        target_indices: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build a 3x3 panel: Row 1 = Target PCA, Row 2 = Predicted PCA, Row 3 = |Pred - Target|."""
        tgt_tiles: list[torch.Tensor] = []
        pred_tiles: list[torch.Tensor] = []
        err_tiles: list[torch.Tensor] = []

        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            n_p = h_p * w_p
            pred_sel, tgt_sel = cls._select_best_mode(
                pred_planes[plane].detach().float().cpu(),
                target_planes[plane].detach().float().cpu(),
            )
            idx0 = target_indices[plane][0].detach().long().cpu()  # (N_tgt,)
            tgt0 = tgt_sel[0]  # (N_tgt, D)
            pred0 = pred_sel[0]  # (N_tgt, D)

            # Fit a shared PCA basis on both target and predicted tokens so colors align directly.
            joint = torch.cat([tgt_sel.reshape(-1, tgt0.shape[-1]), pred_sel.reshape(-1, pred0.shape[-1])], dim=0)
            mean, basis, _, _ = cls._fit_pca_basis(joint)
            _, min_v, max_v = cls._project_to_rgb(torch.cat([tgt0, pred0], dim=0), mean, basis)
            tgt_rgb, _, _ = cls._project_to_rgb(tgt0, mean, basis, min_v, max_v)
            pred_rgb, _, _ = cls._project_to_rgb(pred0, mean, basis, min_v, max_v)

            tgt_canvas = torch.full((n_p, 3), 0.12)
            pred_canvas = torch.full((n_p, 3), 0.12)
            tgt_canvas[idx0] = tgt_rgb
            pred_canvas[idx0] = pred_rgb

            err_tok = (pred0 - tgt0).norm(dim=-1)  # (N_tgt,)
            err_norm = err_tok / max(float(err_tok.max().item()), 1e-6)
            err_canvas = torch.zeros(n_p)
            err_canvas[idx0] = err_norm

            tgt_tiles.append(cls._resize_tile(tgt_canvas.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
            pred_tiles.append(cls._resize_tile(pred_canvas.reshape(h_p, w_p, 3).permute(2, 0, 1), tile_size))
            err_tiles.append(cls._resize_tile(cls._heatmap_rgb(err_canvas.reshape(h_p, w_p)), tile_size))

        return torch.cat(
            [torch.cat(tgt_tiles, dim=2), torch.cat(pred_tiles, dim=2), torch.cat(err_tiles, dim=2)],
            dim=1,
        )  # (3, 3 * tile_size, 3 * tile_size)

    @classmethod
    def compute_representation_metrics(
        cls,
        lifted_planes: dict[str, torch.Tensor],
        pred_planes: dict[str, torch.Tensor],
        target_planes: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Compute PCA variance, effective rank, std, cosine sim, and L2 error per plane."""
        metrics: dict[str, float] = {}
        for plane in cls.PLANE_ORDER:
            lifted = lifted_planes[plane].detach().float()  # (B, N_p, D)
            _, _, var_ratio, eff_rank = cls._fit_pca_basis(lifted.reshape(-1, lifted.shape[-1]))
            metrics[f"repr/lifted_std_{plane}"] = float(lifted.std(dim=0).mean().item())
            metrics[f"repr/lifted_eff_rank_{plane}"] = eff_rank
            metrics[f"repr/lifted_pca_var3_{plane}"] = float(var_ratio.sum().item())

            pred_sel, tgt_sel = cls._select_best_mode(
                pred_planes[plane].detach().float(),
                target_planes[plane].detach().float(),
            )
            metrics[f"repr/pred_std_{plane}"] = float(pred_sel.std(dim=0).mean().item())
            cos = F.cosine_similarity(pred_sel, tgt_sel, dim=-1).mean().item()
            l2 = (pred_sel - tgt_sel).pow(2).mean().sqrt().item()
            metrics[f"repr/pred_tgt_cos_{plane}"] = float(cos)
            metrics[f"repr/pred_tgt_l2_{plane}"] = float(l2)
        return metrics
