"""Thin CLI entrypoint for Holo-Plane-JEPA checkpoint evaluation (`holo-plane-jepa-eval`)."""

import argparse
import sys
from pathlib import Path

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator
from holo_plane_jepa.logging_utils.loguru_configurator import LoguruConfigurator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for holo-plane-jepa-eval."""
    parser = argparse.ArgumentParser(description="Evaluate a Holo-Plane-JEPA checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved model checkpoint.")
    parser.add_argument("--log-dir", type=str, default="runs/eval", help="Directory for evaluation logs.")
    parser.add_argument("--logging-config", type=str, default=None, help="Optional logging YAML path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Configure logging once, load config + checkpoint, and run PlaneCollapseEvaluator."""
    args = parse_args(argv)
    loader = ConfigLoader()
    try:
        log_cfg: LoggingConfig | None
        if args.logging_config is not None:
            log_cfg = loader.load_logging_config(Path(args.logging_config))
        else:
            default_log_path = Path("configs/logging/default.yaml")
            log_cfg = loader.load_logging_config(default_log_path) if default_log_path.is_file() else None

        LoguruConfigurator.configure(log_dir=args.log_dir, config=log_cfg, rank=0, stage="evaluate")
        cfg = loader.load(Path(args.config))
        LoguruConfigurator.log_run_metadata(
            cfg=cfg,
            config_path=args.config,
            seed=int(cfg.get("seed", 42)),
            device=str(cfg.get("device", "cpu")),
        )
        PlaneCollapseEvaluator().run(cfg, checkpoint_path=args.checkpoint, logging_config=log_cfg)
    except Exception as exc:  # noqa: BLE001 — Section 9.7 top-level entry-point error boundary.
        LoguruConfigurator.log_exception_once(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
