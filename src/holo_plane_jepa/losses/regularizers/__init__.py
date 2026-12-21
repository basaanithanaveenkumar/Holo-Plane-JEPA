"""Regularization penalty losses."""

from holo_plane_jepa.losses.regularizers.mode_diversity_loss import ModeDiversityLoss
from holo_plane_jepa.losses.regularizers.sigreg_loss import SigRegLoss

__all__ = ["ModeDiversityLoss", "SigRegLoss"]
