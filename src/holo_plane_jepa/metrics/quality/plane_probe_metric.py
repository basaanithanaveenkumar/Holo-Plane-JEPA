"""Independent linear probe quality metric over frozen HW, DH, WD, and joint 3D TPV features."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from holo_plane_jepa.core.base.base_metric import BaseMetric
from holo_plane_jepa.core.registries import METRICS
from holo_plane_jepa.nn.layers.heads.plane_probe import PlaneProbe


@METRICS.register()
class PlaneProbeMetric(BaseMetric):
    """Fits linear PlaneProbes per plane and jointly to quantify 3D geometry retention."""

    def __init__(
        self,
        probe_steps: int = 150,
        probe_lr: float = 5e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        if probe_steps <= 0:
            raise ValueError(f"probe_steps must be positive, got {probe_steps}.")
        if probe_lr <= 0.0:
            raise ValueError(f"probe_lr must be positive, got {probe_lr}.")
        self.probe_steps = probe_steps
        self.probe_lr = probe_lr
        self.weight_decay = weight_decay

    @staticmethod
    def compute_r2(preds: Tensor, targets: Tensor) -> float:
        """Compute coefficient of determination (R^2) over flattened coordinates."""
        ss_res = float(((targets - preds) ** 2).sum().item())
        mean_tgt = targets.mean(dim=0, keepdim=True)
        ss_tot = float(((targets - mean_tgt) ** 2).sum().item())
        if ss_tot <= 1e-8:
            return 0.0
        return 1.0 - (ss_res / ss_tot)

    def _fit_and_eval_probe(
        self,
        train_feats: Tensor,
        train_targets: Tensor,
        val_feats: Tensor,
        val_targets: Tensor,
    ) -> tuple[float, float]:
        probe = PlaneProbe(
            num_tokens=train_feats.shape[1],
            embed_dim=train_feats.shape[2],
            out_dim=train_targets.shape[1],
        )
        optimizer = torch.optim.AdamW(
            probe.parameters(),
            lr=self.probe_lr,
            weight_decay=self.weight_decay,
        )
        probe.train()
        for _ in range(self.probe_steps):
            optimizer.zero_grad()
            preds = probe(train_feats)
            loss = F.mse_loss(preds, train_targets)
            loss.backward()
            optimizer.step()

        probe.eval()
        with torch.no_grad():
            val_preds = probe(val_feats)
            val_mse = float(F.mse_loss(val_preds, val_targets).item())
            val_r2 = self.compute_r2(val_preds, val_targets)
        return val_mse, val_r2

    def compute(
        self,
        train_planes: dict[str, Tensor],
        train_coords: Tensor,
        val_planes: dict[str, Tensor],
        val_coords: Tensor,
    ) -> dict[str, Any]:
        """Train independent HW/DH/WD and joint 3D probes and detect plane collapse."""
        if train_coords.ndim == 2:
            train_coords = train_coords.unsqueeze(1)
        if val_coords.ndim == 2:
            val_coords = val_coords.unsqueeze(1)
        plane_targets = {"hw": (0, 1), "dh": (1, 2), "wd": (0, 2)}
        report: dict[str, Any] = {}
        for plane, axes in plane_targets.items():
            val_feats = val_planes[plane]
            report[f"std_{plane}"] = float(val_feats.std(dim=0).mean().item())
            train_tgt = train_coords[:, :, list(axes)].flatten(1, 2)
            val_tgt = val_coords[:, :, list(axes)].flatten(1, 2)
            mse, r2 = self._fit_and_eval_probe(
                train_feats=train_planes[plane],
                train_targets=train_tgt,
                val_feats=val_feats,
                val_targets=val_tgt,
            )
            report[f"mse_{plane}"] = mse
            report[f"r2_{plane}"] = r2

        all_train = torch.cat([train_planes[p] for p in ("hw", "dh", "wd")], dim=1)
        all_val = torch.cat([val_planes[p] for p in ("hw", "dh", "wd")], dim=1)
        mse_all, r2_all = self._fit_and_eval_probe(
            train_feats=all_train,
            train_targets=train_coords.flatten(1, 2),
            val_feats=all_val,
            val_targets=val_coords.flatten(1, 2),
        )
        report["mse_all_3d"] = mse_all
        report["r2_all_3d"] = r2_all

        min_std = min(report["std_hw"], report["std_dh"], report["std_wd"])
        r2_hw, r2_dh, r2_wd = report["r2_hw"], report["r2_dh"], report["r2_wd"]
        asymmetric_drop = (r2_hw - min(r2_dh, r2_wd)) > 0.35
        vertical_failed = (r2_hw > 0.5) and (r2_dh < 0.25 or r2_wd < 0.25)
        report["vertical_collapse_detected"] = bool(asymmetric_drop or vertical_failed)
        report["representation_collapse_detected"] = bool(min_std < 5e-3)
        return report
