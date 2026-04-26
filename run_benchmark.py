r"""
KTC Evaluation Framework - Main Entry Point

This script runs the full benchmark: loads data, runs methods, computes metrics,
and generates visualizations across all 7 difficulty levels.

Usage:
    python run_benchmark.py --config configs/baseline.yaml
    python run_benchmark.py --methods linear_reconstruction gauss_newton cnn_postproc --levels 1 4 7
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from experiment_runner import ExperimentRunner

# Import to register all methods
import methods.ktc_methods  # noqa: F401



def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run KTC Benchmark Framework")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/ktc2023",
        help="Path to KTC dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for results",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=None,
        help="List of methods to run (overrides config)",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        choices=list(range(1, 8)),
        default=None,
        help="Difficulty levels to evaluate (1-7)",
    )
    parser.add_argument(
        "--samples",
        type=str,
        nargs="+",
        choices=["A", "B", "C"],
        default=None,
        help="Samples to evaluate (A, B, C)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="Generate visualization outputs",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        default=True,
        help="Generate HTML/PDF report",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    logger = logging.getLogger(__name__)

    # Load config
    config = load_config(args.config) if Path(args.config).exists() else {}

    # CLI overrides config
    methods = args.methods or config.get("methods", [
        "linear_reconstruction",
        "gauss_newton_tv",
        "cnn_postproc",
    ])
    levels = args.levels or config.get("levels", list(range(1, 8)))
    samples = args.samples or config.get("samples", ["A", "B", "C"])

    logger.info("=" * 60)
    logger.info("KTC 2023 Benchmark Framework")
    logger.info("=" * 60)
    logger.info(f"Methods: {methods}")
    logger.info(f"Levels:  {levels}")
    logger.info(f"Samples: {samples}")
    logger.info(f"Output:  {args.output_dir}")
    logger.info("=" * 60)

    # Initialize and run
    runner = ExperimentRunner(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        methods=methods,
        levels=levels,
        samples=samples,
        config=config,
    )

    # Run experiments
    results = runner.run_all()

    # Visualize
    if args.visualize:
        runner.generate_visualizations(results)

    # Report
    if args.report:
        runner.generate_report(results)

    logger.info("Benchmark complete! Results saved to: %s", args.output_dir)


if __name__ == "__main__":
    main()
