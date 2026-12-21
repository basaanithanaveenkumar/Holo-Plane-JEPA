"""Registered training schedules."""

from holo_plane_jepa.training.schedules.layer_freeze_schedule import LayerFreezeSchedule
from holo_plane_jepa.training.schedules.layer_group_inspector import LayerGroupInspector

__all__ = ["LayerFreezeSchedule", "LayerGroupInspector"]
