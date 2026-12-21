"""Thin CLI entry points for training and evaluation."""

from holo_plane_jepa.cli.evaluate import main as evaluate_main
from holo_plane_jepa.cli.train import main as train_main

__all__ = ["evaluate_main", "train_main"]
