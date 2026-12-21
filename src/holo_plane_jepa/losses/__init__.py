"""Loss modules grouped strictly into objectives, regularizers, and composite."""

from holo_plane_jepa.losses.composite import TriPlaneJepaLoss
from holo_plane_jepa.losses.objectives import (
    DifferentiableSignedMatcher,
    RelaxedWtaLoss,
    RouterAlignmentLoss,
    SmoothL1LatentLoss,
)
from holo_plane_jepa.losses.regularizers import ModeDiversityLoss, SigRegLoss

__all__ = [
    "DifferentiableSignedMatcher",
    "ModeDiversityLoss",
    "RelaxedWtaLoss",
    "RouterAlignmentLoss",
    "SigRegLoss",
    "SmoothL1LatentLoss",
    "TriPlaneJepaLoss",
]
