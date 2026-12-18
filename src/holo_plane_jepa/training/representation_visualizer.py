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
    def _get_camera_tiles(cls, images: torch.Tensor, tile_size: int, num_cams: int = 3) -> list[torch.Tensor]:
        """Extract normalized ``(3, tile_size, tile_size)`` reference camera tiles for sample 0."""
        sample_imgs = images[0].detach().float().cpu()  # (N_cam, C, H, W)
        n_cam = sample_imgs.shape[0]
        tiles: list[torch.Tensor] = []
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
                tiles.append(cls._resize_tile(img, tile_size, mode="bilinear"))
            else:
                tiles.append(torch.full((3, tile_size, tile_size), 0.1))
        return tiles

    @staticmethod
    def _pack_grid(rows: list[list[torch.Tensor]], gap: int = 4) -> torch.Tensor:
        """Assemble a list of tile rows into one image with crisp dark gaps separating planes."""
        packed_rows: list[torch.Tensor] = []
        for row in rows:
            if not row:
                continue
            h_t = row[0].shape[1]
            v_sep = torch.full((3, h_t, gap), 0.04)
            parts: list[torch.Tensor] = []
            for idx, tile in enumerate(row):
                if idx > 0:
                    parts.append(v_sep)
                parts.append(tile)
            packed_rows.append(torch.cat(parts, dim=2))

        w_total = packed_rows[0].shape[2]
        h_sep = torch.full((3, gap, w_total), 0.04)
        out_parts: list[torch.Tensor] = []
        for idx, r_tensor in enumerate(packed_rows):
            if idx > 0:
                out_parts.append(h_sep)
            out_parts.append(r_tensor)
        return torch.cat(out_parts, dim=1)

    @classmethod
    def build_original_vs_lifted_panel(
        cls,
        images: torch.Tensor,
        lifted_planes: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build a 2x3 comparison image: Row 1 = Reference Cameras, Row 2 = Lifted TPV PCA-RGB."""
        cam_tiles = cls._get_camera_tiles(images, tile_size, num_cams=3)

        lifted_tiles: list[torch.Tensor] = []
        for plane in cls.PLANE_ORDER:
            feats = lifted_planes[plane].detach().float().cpu()  # (B, N_p, D)
            h_p, w_p = plane_shapes[plane]
            mean, basis, _, _ = cls._fit_pca_basis(feats.reshape(-1, feats.shape[-1]))
            rgb_tokens, _, _ = cls._project_to_rgb(feats[0], mean, basis)  # (N_p, 3)
            grid = rgb_tokens.reshape(h_p, w_p, 3).permute(2, 0, 1)  # (3, H_p, W_p)
            lifted_tiles.append(cls._resize_tile(grid, tile_size, mode="nearest"))

        return cls._pack_grid([cam_tiles, lifted_tiles])

    @classmethod
    def build_target_vs_predicted_panel(
        cls,
        images: torch.Tensor,
        target_planes: dict[str, torch.Tensor],
        pred_planes: dict[str, torch.Tensor],
        target_indices: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build 4x3 panel: Ref Cams, Target PCA, Predicted PCA, |Pred - Target| across HW/DH/WD."""
        cam_tiles = cls._get_camera_tiles(images, tile_size, num_cams=3)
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

        return cls._pack_grid([cam_tiles, tgt_tiles, pred_tiles, err_tiles])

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

    @staticmethod
    def set_attention_capture(model: torch.nn.Module, enabled: bool) -> None:
        """Enable or disable attention-weight capture on all attention modules."""
        for module in model.modules():
            if hasattr(module, "capture_attn"):
                module.capture_attn = enabled
                if not enabled and hasattr(module, "last_attn_weights"):
                    module.last_attn_weights = None

    @classmethod
    def _viridis_rgb(cls, map_2d: torch.Tensor) -> torch.Tensor:
        """Map normalized ``(H, W)`` values in ``[0, 1]`` to a high-contrast DINO-like plasma/viridis RGB."""
        v = torch.clamp(map_2d, 0.0, 1.0)
        r = torch.clamp(1.6 * v - 0.35, 0.0, 1.0)
        g = torch.clamp(1.3 * v.pow(1.4), 0.0, 1.0)
        b = torch.clamp(0.55 - 0.4 * v + 0.6 * (1.0 - (v - 0.35).abs() * 2.5), 0.0, 1.0)
        return torch.stack([r, g, b], dim=0)  # (3, H, W)

    @classmethod
    def _overlay_heatmap(cls, img: torch.Tensor, attn_2d: torch.Tensor, tile_size: int) -> torch.Tensor:
        """Upsample a 2D attention map and blend it over a ``(3, H, W)`` image."""
        normed = attn_2d.detach().float().cpu()
        lo, hi = float(normed.min()), float(normed.max())
        normed = ((normed - lo) / max(hi - lo, 1e-6)).pow(0.75)
        heat = F.interpolate(
            normed.unsqueeze(0).unsqueeze(0),
            size=(tile_size, tile_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)  # (tile_size, tile_size)
        heat = torch.clamp(heat, 0.0, 1.0)
        heat_rgb = cls._viridis_rgb(heat)  # (3, tile_size, tile_size)
        base_rgb = F.interpolate(
            img.unsqueeze(0).float().cpu(),
            size=(tile_size, tile_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)  # (3, tile_size, tile_size)
        # Weight foreground attention strongly (DINO-style highlight) while keeping context visible.
        alpha = (0.25 + 0.65 * heat).unsqueeze(0)
        blended = torch.clamp((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0.0, 1.0)
        return cls._resize_tile(blended, tile_size, mode="bilinear")

    @classmethod
    def build_vit_attention_overlay_panel(
        cls,
        images: torch.Tensor,
        vit_attn: torch.Tensor,
        tile_size: int = 96,
        max_heads: int = 8,
    ) -> torch.Tensor:
        """Build ViT backbone attention grid: [Ref Cam, Mean, Head 0..K-1] overlaid on image."""
        sample_imgs = images[0].detach().float().cpu()  # (N_cam, C, H, W)
        n_cam = min(3, sample_imgs.shape[0])
        cam_attn = vit_attn[:n_cam].detach().float().cpu()  # (N_cam, H_heads, N_img, N_img)
        n_img = cam_attn.shape[-1]
        g_h = math.isqrt(n_img)
        g_w = n_img // g_h
        center_q = n_img // 2
        n_heads = min(max_heads, cam_attn.shape[1])

        rows: list[list[torch.Tensor]] = []
        for c_idx in range(n_cam):
            img = sample_imgs[c_idx]
            if img.shape[0] == 1:
                img = img.expand(3, -1, -1)
            elif img.shape[0] > 3:
                img = img[:3]
            lo, hi = float(img.min()), float(img.max())
            if lo < 0.0 or hi > 1.0:
                img = (img - lo) / max(hi - lo, 1e-6)

            orig_tile = cls._resize_tile(img, tile_size, mode="bilinear")
            head_maps = cam_attn[c_idx, :, center_q, :].reshape(-1, g_h, g_w)  # (H_heads, G_h, G_w)
            tiles = [orig_tile, cls._overlay_heatmap(img, head_maps.mean(dim=0), tile_size)]
            for h_idx in range(n_heads):
                tiles.append(cls._overlay_heatmap(img, head_maps[h_idx], tile_size))
            rows.append(tiles)

        return cls._pack_grid(rows)

    @classmethod
    def build_vit_attention_heads_raw_panel(
        cls,
        images: torch.Tensor,
        vit_attn: torch.Tensor,
        tile_size: int = 96,
        max_heads: int = 8,
    ) -> torch.Tensor:
        """Build ViT raw head maps with reference camera image as Column 0: [Ref Cam, Head 0..K-1]."""
        cam_tiles = cls._get_camera_tiles(images, tile_size, num_cams=3)
        cam_attn = vit_attn[:3].detach().float().cpu()  # (N_cam, H_heads, N_img, N_img)
        n_cam = cam_attn.shape[0]
        n_img = cam_attn.shape[-1]
        g_h = math.isqrt(n_img)
        g_w = n_img // g_h
        center_q = n_img // 2
        n_heads = min(max_heads, cam_attn.shape[1])

        rows: list[list[torch.Tensor]] = []
        for c_idx in range(n_cam):
            head_maps = cam_attn[c_idx, :n_heads, center_q, :].reshape(n_heads, g_h, g_w)
            tiles: list[torch.Tensor] = [cam_tiles[c_idx]]
            for h_idx in range(n_heads):
                hm = head_maps[h_idx]
                hm_norm = (hm - hm.min()) / max(float((hm.max() - hm.min()).item()), 1e-6)
                up = F.interpolate(
                    hm_norm.unsqueeze(0).unsqueeze(0),
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                tiles.append(cls._resize_tile(cls._viridis_rgb(up), tile_size, mode="bilinear"))
            rows.append(tiles)
        return cls._pack_grid(rows)

    @classmethod
    def build_tpv_plane_attention_panel(
        cls,
        images: torch.Tensor,
        self_attn: torch.Tensor,
        cross_attn: torch.Tensor,
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build 3x3 TPV attention panel: Row 0 = Ref Cams, Row 1 = Self-Attn, Row 2 = Cross-Attn."""
        cam_tiles = cls._get_camera_tiles(images, tile_size, num_cams=3)
        counts = [plane_shapes[p][0] * plane_shapes[p][1] for p in cls.PLANE_ORDER]
        self_salience = self_attn[0].detach().float().cpu().mean(dim=(0, 1))  # (N_tpv,)
        cross_focus = cross_attn[0].detach().float().cpu().max(dim=-1).values.mean(dim=0)  # (N_tpv,)

        self_splits = torch.split(self_salience, counts)
        cross_splits = torch.split(cross_focus, counts)

        row_self: list[torch.Tensor] = []
        row_cross: list[torch.Tensor] = []
        for idx, plane in enumerate(cls.PLANE_ORDER):
            h_p, w_p = plane_shapes[plane]
            s_map = self_splits[idx].reshape(h_p, w_p)
            s_norm = (s_map - s_map.min()) / max(float((s_map.max() - s_map.min()).item()), 1e-6)
            row_self.append(cls._resize_tile(cls._heatmap_rgb(s_norm), tile_size, mode="nearest"))

            c_map = cross_splits[idx].reshape(h_p, w_p)
            c_norm = (c_map - c_map.min()) / max(float((c_map.max() - c_map.min()).item()), 1e-6)
            row_cross.append(cls._resize_tile(cls._heatmap_rgb(c_norm), tile_size, mode="nearest"))

        return cls._pack_grid([cam_tiles, row_self, row_cross])

    @classmethod
    def build_predictor_attention_panel(
        cls,
        images: torch.Tensor,
        pred_attns: dict[str, torch.Tensor],
        target_indices: dict[str, torch.Tensor],
        plane_shapes: dict[str, tuple[int, int]],
        tile_size: int = 96,
    ) -> torch.Tensor:
        """Build 3x3 predictor TPV attention panel: Ref Cams, Spatial Target Attn, Token Matrix."""
        cam_tiles = cls._get_camera_tiles(images, tile_size, num_cams=3)
        row_spatial: list[torch.Tensor] = []
        row_matrix: list[torch.Tensor] = []

        for plane in cls.PLANE_ORDER:
            h_p, w_p = plane_shapes[plane]
            n_p = h_p * w_p
            idx0 = target_indices[plane][0].detach().long().cpu()
            n_tgt = idx0.numel()

            attn0 = pred_attns[plane][0].detach().float().cpu().mean(dim=0)  # (N_seq, N_seq)
            tgt_rows = attn0[-n_tgt:, :]  # (N_tgt, N_seq)
            # Average incoming attention per target query from context + target tokens.
            tgt_sal = tgt_rows[:, -n_tgt:].mean(dim=0)  # (N_tgt,)
            tgt_sal = (tgt_sal - tgt_sal.min()) / max(float((tgt_sal.max() - tgt_sal.min()).item()), 1e-6)

            canvas = torch.zeros(n_p)
            canvas[idx0] = tgt_sal
            row_spatial.append(cls._resize_tile(cls._heatmap_rgb(canvas.reshape(h_p, w_p)), tile_size))

            mat_norm = (tgt_rows - tgt_rows.min()) / max(float((tgt_rows.max() - tgt_rows.min()).item()), 1e-6)
            row_matrix.append(cls._resize_tile(cls._heatmap_rgb(mat_norm), tile_size, mode="bilinear"))

        return cls._pack_grid([cam_tiles, row_spatial, row_matrix])

