#!/usr/bin/env python3
"""
Institutional CLI Runner for the Systematic Cross-Sectional Equity Alpha Pipeline.

Usage example:
    python main.py --data raw_crsp_data.parquet --output reports/ --aum 100000000 --splits 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.pipeline import PipelineConfig, SystematicTradingPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Execute the end-to-end Systematic Cross-Sectional Equity Alpha Pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=str,
        default="raw_crsp_data.parquet",
        help="Path to local CRSP Parquet file or WRDS cache directory.",
    )
    parser.add_argument(
        "--wrds",
        action="store_true",
        help="Download fresh CRSP tables from WRDS via WRDSFetcher instead of reading --data.",
    )
    parser.add_argument(
        "--wrds-username",
        type=str,
        default=None,
        help="Optional WRDS account username (defaults to WRDS_USERNAME env var).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2014-01-01",
        help="WRDS query start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="2024-12-31",
        help="WRDS query end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/",
        help="Directory to export strategy reports, weights, predictions, and metrics.",
    )
    parser.add_argument(
        "--holding-period",
        type=int,
        default=5,
        help="Forward holding horizon in trading days (and CV purge gap).",
    )
    parser.add_argument(
        "--execution-lag",
        type=int,
        default=1,
        help="Trading-day lag between signal close (t) and execution close (t + lag).",
    )
    parser.add_argument(
        "--aum",
        type=float,
        default=100_000_000.0,
        help="Portfolio assets under management (AUM) in USD.",
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
        help="Number of purged expanding walk-forward CV splits.",
    )
    parser.add_argument(
        "--quantiles",
        type=int,
        default=None,
        help=(
            "Number of quantile buckets (defaults to 10 for broad universes, "
            "dynamically adjusting to 3 when cross-section N < 50)."
        ),
    )
    parser.add_argument(
        "--weighting-scheme",
        type=str,
        choices=("equal", "rank_weighted"),
        default="equal",
        help="Intra-leg portfolio weighting rule.",
    )
    parser.add_argument(
        "--liquidity-mode",
        type=str,
        choices=("warn", "cap", "ignore"),
        default="warn",
        help="Behavior when single-day trade notional exceeds max ADV participation.",
    )
    parser.add_argument(
        "--no-alphalens",
        action="store_true",
        help="Skip optional Alphalens multi-horizon factor attribution.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO logs and console tear-sheet printing.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    return build_parser().parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning POSIX exit code."""
    args = parse_args(argv)

    log_level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("main")

    try:
        explicit_quantiles = args.quantiles is not None
        config = PipelineConfig(
            data_path=Path(args.data),
            use_wrds=bool(args.wrds),
            wrds_username=args.wrds_username,
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=Path(args.output),
            holding_period=int(args.holding_period),
            execution_lag=int(args.execution_lag),
            purge_holding_period=int(args.holding_period),
            aum=float(args.aum),
            n_splits=int(args.splits),
            num_quantiles=int(args.quantiles) if explicit_quantiles else 10,
            auto_adjust_quantiles=not explicit_quantiles,
            weighting_scheme=args.weighting_scheme,
            liquidity_mode=args.liquidity_mode,
            run_alphalens=not bool(args.no_alphalens),
            print_report=not bool(args.quiet),
        )
        pipeline = SystematicTradingPipeline(config=config)
        pipeline.run()
        return 0
    except KeyboardInterrupt:
        logger.error("Pipeline execution interrupted by user.")
        return 130
    except Exception as exc:
        logger.exception("Pipeline execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
