"""Registered visualizers for TPV PCA, attention maps, and collapse diagnostics."""

from holo_plane_jepa.visualization.attention_visualizer import AttentionVisualizer
from holo_plane_jepa.visualization.image_canvas import ImageCanvas
from holo_plane_jepa.visualization.pca_visualizer import PcaVisualizer
from holo_plane_jepa.visualization.tpv_affinity_visualizer import TpvAffinityVisualizer
from holo_plane_jepa.visualization.tpv_diagnostics_visualizer import TpvDiagnosticsVisualizer

__all__ = [
    "AttentionVisualizer",
    "ImageCanvas",
    "PcaVisualizer",
    "TpvAffinityVisualizer",
    "TpvDiagnosticsVisualizer",
]
