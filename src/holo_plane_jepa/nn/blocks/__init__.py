"""Composite neural network blocks registered in ``BLOCKS``."""

from holo_plane_jepa.nn.blocks.encoders.tpv_temporal_self_attention import (
    TpvTemporalSelfAttention,
)
from holo_plane_jepa.nn.blocks.encoders.transformer_block import TransformerBlock
from holo_plane_jepa.nn.blocks.encoders.vision_transformer import VisionTransformer
from holo_plane_jepa.nn.blocks.lifters.tpv_view_lifter import TpvViewLifter
from holo_plane_jepa.nn.blocks.predictors.cross_plane_predictor import (
    CrossPlanePredictor,
)
from holo_plane_jepa.nn.blocks.predictors.jepa_predictor import JepaPredictor
from holo_plane_jepa.nn.blocks.predictors.router_cross_plane_predictor import (
    RouterCrossPlanePredictor,
)
from holo_plane_jepa.nn.blocks.predictors.sinkhorn_cross_plane_predictor import (
    SinkhornCrossPlanePredictor,
)

__all__ = [
    "CrossPlanePredictor",
    "JepaPredictor",
    "RouterCrossPlanePredictor",
    "SinkhornCrossPlanePredictor",
    "TpvTemporalSelfAttention",
    "TpvViewLifter",
    "TransformerBlock",
    "VisionTransformer",
]
