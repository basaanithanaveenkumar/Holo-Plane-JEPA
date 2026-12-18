"""CLI entrypoint for Holo-Plane-JEPA training and TensorBoard evaluation."""

import argparse
from pathlib import Path

from holo_plane_jepa.config.config_loader import ConfigLoader
from holo_plane_jepa.training.plane_collapse_evaluator import PlaneCollapseEvaluator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for holo-plane-jepa-train."""
    parser = argparse.ArgumentParser(description="Train and evaluate Holo-Plane-JEPA from a YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--steps", type=int, default=None, help="Override eval.jepa_steps.")
    parser.add_argument("--log-dir", type=str, default=None, help="Override eval.tensorboard.log_dir.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load YAML config, apply optional overrides, and run PlaneCollapseEvaluator."""
    args = parse_args(argv)
    cfg = ConfigLoader().load(Path(args.config))
    if args.steps is not None:
        cfg.setdefault("eval", {})["jepa_steps"] = int(args.steps)
    if args.log_dir is not None:
        tb_cfg = cfg.setdefault("eval", {}).setdefault("tensorboard", {})
        tb_cfg["enabled"] = True
        tb_cfg["log_dir"] = args.log_dir
    PlaneCollapseEvaluator().run(cfg)


if __name__ == "__main__":
    main()
