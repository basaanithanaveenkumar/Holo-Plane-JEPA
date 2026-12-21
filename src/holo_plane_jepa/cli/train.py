"""Thin CLI entrypoint for Holo-Plane-JEPA training (`holo-plane-jepa-train`)."""

import argparse
import sys
from pathlib import Path

from holo_plane_jepa.core.config_loader import ConfigLoader
from holo_plane_jepa.core.schemas.logging_config import LoggingConfig
from holo_plane_jepa.evaluation.plane_collapse_evaluator import PlaneCollapseEvaluator
from holo_plane_jepa.logging_utils.loguru_configurator import LoguruConfigurator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for holo-plane-jepa-train."""
    parser = argparse.ArgumentParser(description="Train and evaluate Holo-Plane-JEPA from a YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--steps", type=int, default=None, help="Override eval.jepa_steps.")
    parser.add_argument("--log-dir", type=str, default=None, help="Override eval.tensorboard.log_dir.")
    parser.add_argument("--resume", type=str, default=None, help="Resume from saved checkpoint.")
    parser.add_argument("--logging-config", type=str, default=None, help="Optional logging YAML path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Configure logging once, load config, and run training + evaluation."""
    args = parse_args(argv)
    loader = ConfigLoader()
    try:
        log_cfg: LoggingConfig | None
        if args.logging_config is not None:
            log_cfg = loader.load_logging_config(Path(args.logging_config))
        else:
            default_log_path = Path("configs/logging/default.yaml")
            log_cfg = loader.load_logging_config(default_log_path) if default_log_path.is_file() else None

        cfg = loader.load(Path(args.config))
        if args.steps is not None:
            cfg.setdefault("eval", {})["jepa_steps"] = int(args.steps)
        if args.log_dir is not None:
            tb_cfg = cfg.setdefault("eval", {}).setdefault("tensorboard", {})
            tb_cfg["enabled"] = True
            tb_cfg["log_dir"] = args.log_dir

        tb_dir = (cfg.get("eval") or {}).get("tensorboard", {}).get("log_dir", args.log_dir or "runs/tpv_jepa")
        LoguruConfigurator.configure(log_dir=tb_dir, config=log_cfg, rank=0, stage="train")
        LoguruConfigurator.log_run_metadata(
            cfg=cfg,
            config_path=args.config,
            seed=int(cfg.get("seed", 42)),
            device=str(cfg.get("device", "cpu")),
        )
        PlaneCollapseEvaluator().run(cfg, resume_path=args.resume, logging_config=log_cfg)
    except Exception as exc:  # noqa: BLE001 — Section 9.7 top-level entry-point error boundary.
        LoguruConfigurator.log_exception_once(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
