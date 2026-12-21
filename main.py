#!/usr/bin/env python3
"""
CLI Runner for the Phase 3.5 Systematic Cross-Sectional Equity Alpha Pipeline.

Usage example:
    python main.py --data data/raw --output reports/
    python main.py --data data/raw --output reports/ --run-final-test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.pipeline import PipelineConfig, SystematicTradingPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the Phase 3.5 CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Execute the Phase 3.5 Systematic Cross-Sectional Equity Alpha Pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw",
        help="Path to local WRDS Parquet directory (crsp_dsf, stocknames, dsedelist, dsi, ff_factors).",
    )
    parser.add_argument(
        "--wrds",
        action="store_true",
        help="Download fresh CRSP & Fama-French tables from WRDS via WRDSFetcher.",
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
        default=None,
        help="WRDS query start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="WRDS query end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/",
        help="Directory to export predictions, weights, bootstrap CIs, FDR tables, and JSON telemetry.",
    )
    parser.add_argument(
        "--delisting-sensitivity",
        type=str,
        choices=("shumway", "-100%", "0%", "pessimistic", "optimistic"),
        default="shumway",
        help="Missing DLRET sensitivity mode.",
    )
    parser.add_argument(
        "--quantiles",
        type=int,
        default=5,
        help="Number of cross-sectional quantile buckets (5 primary; 10 sensitivity).",
    )
    parser.add_argument(
        "--fee-bps",
        type=float,
        default=5.0,
        help="One-way linear fee rate c in bps (Cost_t = 2c * Turnover_t).",
    )
    parser.add_argument(
        "--borrow-bps",
        type=float,
        default=50.0,
        help="Annualized short borrow rate b in bps (drag = 0.5 * b / 252).",
    )
    parser.add_argument(
        "--use-market-impact",
        action="store_true",
        help="Enable optional Almgren-Chriss market impact and ADV participation guards (disabled by default).",
    )
    parser.add_argument(
        "--aum",
        type=float,
        default=100_000_000.0,
        help="Portfolio assets under management (AUM) in USD (used only if --use-market-impact).",
    )
    parser.add_argument(
        "--liquidity-mode",
        type=str,
        choices=("ignore", "warn", "cap"),
        default="ignore",
        help="ADV guard behavior when --use-market-impact is enabled.",
    )
    parser.add_argument(
        "--bootstrap-block",
        type=int,
        default=5,
        help="Circular Block Bootstrap block length b (5 primary; 10 or 21 sensitivity).",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=10_000,
        help="Number of Circular Block Bootstrap replications M.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible modeling and Circular Block Bootstrap.",
    )
    parser.add_argument(
        "--run-final-test",
        action="store_true",
        help="Unlock evaluation on the 2024 final test set (locked by default).",
    )
    parser.add_argument(
        "--profile",
        choices=("v1", "v2"),
        default="v1",
        help="v1 (default) reproduces the published results; v2 applies the review fixes and tests 2025.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing results already in the output folder.",
    )
    parser.add_argument(
        "--wrds-cache-dir",
        type=str,
        default=None,
        help="Folder for downloaded WRDS files (default data/raw). Use a new folder for new date ranges.",
    )
    parser.add_argument(
        "--crsp-format",
        choices=("siz", "ciz"),
        default=None,
        help="CRSP table format for --wrds: siz (legacy, ends Dec 2024; v1 default) or ciz (v2 default).",
    )
    parser.add_argument(
        "--force-reload",
        action="store_true",
        help="With --wrds, re-query WRDS even if cached parquet files exist.",
    )
    parser.add_argument(
        "--tie-break",
        choices=("permno", "split"),
        default=None,
        help="Quantile boundary ties: 'permno' (as reported) or 'split' (equal fractional weights).",
    )
    parser.add_argument(
        "--run-alphalens",
        action="store_true",
        help="Run optional Alphalens diagnostics (disabled by default).",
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
        kw = dict(
            data_path=Path(args.data),
            use_wrds=bool(args.wrds),
            wrds_username=args.wrds_username,
            force_reload=bool(args.force_reload),
            tie_break=args.tie_break,
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=Path(args.output),
            delisting_sensitivity=args.delisting_sensitivity,
            num_quantiles=int(args.quantiles),
            fee_rate=float(args.fee_bps) * 1e-4,
            borrow_rate=float(args.borrow_bps) * 1e-4,
            use_market_impact=bool(args.use_market_impact),
            aum=float(args.aum),
            liquidity_mode=args.liquidity_mode,
            bootstrap_block_length=int(args.bootstrap_block),
            bootstrap_n_boot=int(args.bootstrap_reps),
            bootstrap_seed=int(args.seed),
            random_state=int(args.seed),
            run_final_test=bool(args.run_final_test),
            run_alphalens=bool(args.run_alphalens),
            print_report=not bool(args.quiet),
            overwrite=bool(args.overwrite),
            wrds_cache_dir=args.wrds_cache_dir,
            crsp_format=args.crsp_format,
        )
        config = PipelineConfig.for_profile(args.profile, **{k: v for k, v in kw.items() if v is not None})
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
