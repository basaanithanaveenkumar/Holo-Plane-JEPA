"""Primary training objective losses."""

from holo_plane_jepa.losses.objectives.differentiable_signed_matcher import (
    DifferentiableSignedMatcher,
)
from holo_plane_jepa.losses.objectives.relaxed_wta_loss import RelaxedWtaLoss
from holo_plane_jepa.losses.objectives.router_alignment_loss import RouterAlignmentLoss
from holo_plane_jepa.losses.objectives.smooth_l1_latent_loss import SmoothL1LatentLoss

__all__ = [
    "DifferentiableSignedMatcher",
    "RelaxedWtaLoss",
    "RouterAlignmentLoss",
    "SmoothL1LatentLoss",
]
