"""
Circular Block Bootstrap Inference Engine.

Resamples the joint date-level multi-strategy vector Z_t (preserving
contemporaneous cross-strategy covariance and serial dependence within blocks)
with circular wrapping (z_{T+j} = z_j), producing 95% and 99% percentile CIs
for mean daily return, annualized Sharpe ratio, and mean daily Spearman IC.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CircularBlockBootstrap:
    """Joint date-level Circular Block Bootstrap for multi-strategy inference."""

    DEFAULT_BLOCK_LENGTH: int = 5
    SENSITIVITY_BLOCK_LENGTHS: tuple[int, ...] = (5, 10, 21)
    DEFAULT_N_BOOT: int = 10_000
    DEFAULT_SEED: int = 42
    TRADING_DAYS_PER_YEAR: int = 252

    def __init__(
        self,
        block_length: int = DEFAULT_BLOCK_LENGTH,
        n_boot: int = DEFAULT_N_BOOT,
        seed: int = DEFAULT_SEED,
        trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
        batch_size: int = 1000,
    ) -> None:
        if block_length < 1:
            raise ValueError("block_length must be >= 1.")
        if n_boot < 1:
            raise ValueError("n_boot must be >= 1.")
        if trading_days_per_year < 1:
            raise ValueError("trading_days_per_year must be >= 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        self.block_length = int(block_length)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.trading_days_per_year = int(trading_days_per_year)
        self.batch_size = int(batch_size)

    @staticmethod
    def generate_bootstrap_indices(
        n_obs: int,
        block_length: int,
        n_boot: int,
        seed: int,
    ) -> np.ndarray:
        """Generate (n_boot, n_obs) integer index matrix with circular wrapping."""
        if n_obs < 1:
            raise ValueError("n_obs must be >= 1.")
        if block_length < 1:
            raise ValueError("block_length must be >= 1.")
        if n_boot < 1:
            raise ValueError("n_boot must be >= 1.")

        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(float(n_obs) / float(block_length)))
        starts = rng.integers(0, n_obs, size=(n_boot, n_blocks))
        offsets = np.arange(block_length, dtype="int64")
        idx = (starts[:, :, None] + offsets[None, None, :]) % n_obs
        return idx.reshape(n_boot, n_blocks * block_length)[:, :n_obs]

    @staticmethod
    def _normalize_frame(
        data: Union[pd.DataFrame, dict[str, pd.Series]], name: str
    ) -> pd.DataFrame:
        if isinstance(data, dict):
            if not data:
                raise ValueError(f"{name} dictionary must be non-empty.")
            df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in data.items()})
        elif isinstance(data, pd.DataFrame):
            df = data.apply(pd.to_numeric, errors="coerce").copy()
        else:
            raise TypeError(f"Unsupported type for {name}: {type(data)}")

        df.index = pd.to_datetime(df.index).astype("datetime64[ns]")
        df = df.sort_index()
        if df.index.duplicated().any():
            df = df[~df.index.duplicated(keep="last")]
        return df.astype("float64")

    def run(
        self,
        returns_df: Union[pd.DataFrame, dict[str, pd.Series]],
        ic_df: Optional[Union[pd.DataFrame, dict[str, pd.Series]]] = None,
        block_length: Optional[int] = None,
        n_boot: Optional[int] = None,
        seed: Optional[int] = None,
        return_distributions: bool = False,
    ) -> dict[str, Any]:
        """Execute joint Circular Block Bootstrap across all strategies simultaneously.

        Args:
            returns_df: Date-indexed DataFrame (or dict of Series) of strategy daily
                returns / excess returns.
            ic_df: Optional date-indexed DataFrame (or dict of Series) of daily
                Spearman IC aligned on the same dates.
            block_length: Optional override for block length b (default: self.block_length).
            n_boot: Optional override for replication count M (default: self.n_boot).
            seed: Optional override for RNG seed (default: self.seed).
            return_distributions: If True, include raw bootstrap distribution arrays.

        Returns:
            Dictionary containing:
                - 'block_length', 'n_boot', 'seed', 'n_obs', 'strategies'
                - 'results': per-strategy point estimates and 95%/99% percentile CIs
                - 'summary_table': DataFrame summarizing all strategies and metrics
                - 'distributions' (if return_distributions=True)
        """
        b = self.block_length if block_length is None else int(block_length)
        m = self.n_boot if n_boot is None else int(n_boot)
        s = self.seed if seed is None else int(seed)
        if b < 1 or m < 1:
            raise ValueError("block_length and n_boot must be >= 1.")

        ret_frame = self._normalize_frame(returns_df, "returns_df").dropna(how="any")
        if len(ret_frame) < 2:
            raise ValueError("At least 2 joint non-NaN return dates are required for bootstrap.")

        joint_dates = ret_frame.index
        n_obs = len(joint_dates)
        ret_cols = list(ret_frame.columns)
        ret_arr = ret_frame.to_numpy(dtype="float64")
        ann_sqrt = np.sqrt(float(self.trading_days_per_year))

        ic_frame: Optional[pd.DataFrame] = None
        ic_cols: list[str] = []
        ic_arr: Optional[np.ndarray] = None
        if ic_df is not None:
            ic_full = self._normalize_frame(ic_df, "ic_df")
            n_dropped = int((~ic_full.index.isin(joint_dates)).sum())
            if n_dropped:
                logger.info(
                    "Bootstrap: %d IC dates have no matching return date and are excluded "
                    "(e.g. %s). Bootstrap mean IC will differ from the full-sample mean IC.",
                    n_dropped,
                    ", ".join(str(d.date()) for d in ic_full.index[~ic_full.index.isin(joint_dates)][:3]),
                )
            ic_frame = ic_full.reindex(joint_dates)
            ic_cols = list(ic_frame.columns)
            ic_arr = ic_frame.to_numpy(dtype="float64")

        rng = np.random.default_rng(s)
        n_blocks = int(np.ceil(float(n_obs) / float(b)))
        offsets = np.arange(b, dtype="int64")

        k_ret = len(ret_cols)
        mean_ret_dist = np.empty((m, k_ret), dtype="float64")
        sharpe_dist = np.empty((m, k_ret), dtype="float64")

        k_ic = len(ic_cols)
        mean_ic_dist = (
            np.empty((m, k_ic), dtype="float64") if ic_arr is not None else None
        )

        # Process in batches to bound memory while preserving exact sequential RNG draws
        for start_idx in range(0, m, self.batch_size):
            end_idx = min(m, start_idx + self.batch_size)
            cur_b = end_idx - start_idx
            starts = rng.integers(0, n_obs, size=(cur_b, n_blocks))
            idx = ((starts[:, :, None] + offsets[None, None, :]) % n_obs).reshape(
                cur_b, n_blocks * b
            )[:, :n_obs]

            r_boot = ret_arr[idx]  # (cur_b, n_obs, k_ret)
            mu_b = np.mean(r_boot, axis=1)
            sd_b = np.std(r_boot, axis=1, ddof=1)
            sh_b = np.where(sd_b > 1e-15, (mu_b / sd_b) * ann_sqrt, np.nan)

            mean_ret_dist[start_idx:end_idx] = mu_b
            sharpe_dist[start_idx:end_idx] = sh_b

            if ic_arr is not None and mean_ic_dist is not None:
                ic_boot = ic_arr[idx]  # (cur_b, n_obs, k_ic)
                valid_ic_counts = np.sum(~np.isnan(ic_boot), axis=1)
                ic_sums = np.nansum(ic_boot, axis=1)
                mean_ic_dist[start_idx:end_idx] = np.where(
                    valid_ic_counts > 0, ic_sums / np.maximum(valid_ic_counts, 1), np.nan
                )

        def _ci_tuple(arr_1d: np.ndarray, q_lo: float, q_hi: float) -> tuple[float, float]:
            valid = arr_1d[np.isfinite(arr_1d)]
            if len(valid) == 0:
                return (float("nan"), float("nan"))
            lo, hi = np.percentile(valid, [q_lo, q_hi])
            return (float(lo), float(hi))

        results: dict[str, dict[str, Any]] = {}
        summary_rows: list[dict[str, Any]] = []

        for col_i, strat in enumerate(ret_cols):
            r_col = ret_arr[:, col_i]
            mu_pt = float(np.mean(r_col))
            sd_pt = float(np.std(r_col, ddof=1))
            sharpe_pt = (mu_pt / sd_pt) * ann_sqrt if sd_pt > 1e-15 else float("nan")

            ret_ci95 = _ci_tuple(mean_ret_dist[:, col_i], 2.5, 97.5)
            ret_ci99 = _ci_tuple(mean_ret_dist[:, col_i], 0.5, 99.5)
            sh_ci95 = _ci_tuple(sharpe_dist[:, col_i], 2.5, 97.5)
            sh_ci99 = _ci_tuple(sharpe_dist[:, col_i], 0.5, 99.5)

            entry: dict[str, Any] = {
                "mean_daily_return": mu_pt,
                "annualized_return": mu_pt * float(self.trading_days_per_year),
                "annualized_sharpe": sharpe_pt,
                "mean_daily_return_ci95": ret_ci95,
                "mean_daily_return_ci99": ret_ci99,
                "annualized_sharpe_ci95": sh_ci95,
                "annualized_sharpe_ci99": sh_ci99,
            }

            if ic_arr is not None and mean_ic_dist is not None and strat in ic_cols:
                ic_i = ic_cols.index(strat)
                ic_vals = ic_arr[:, ic_i]
                ic_pt = float(np.nanmean(ic_vals)) if np.any(np.isfinite(ic_vals)) else float("nan")
                ic_ci95 = _ci_tuple(mean_ic_dist[:, ic_i], 2.5, 97.5)
                ic_ci99 = _ci_tuple(mean_ic_dist[:, ic_i], 0.5, 99.5)
                entry["mean_daily_ic"] = ic_pt
                entry["mean_daily_ic_ci95"] = ic_ci95
                entry["mean_daily_ic_ci99"] = ic_ci99
            else:
                entry["mean_daily_ic"] = float("nan")
                entry["mean_daily_ic_ci95"] = (float("nan"), float("nan"))
                entry["mean_daily_ic_ci99"] = (float("nan"), float("nan"))

            results[strat] = entry
            summary_rows.append(
                {
                    "strategy": strat,
                    "n_obs": n_obs,
                    "block_length": b,
                    "mean_daily_return": mu_pt,
                    "ret_ci95_low": ret_ci95[0],
                    "ret_ci95_high": ret_ci95[1],
                    "ret_ci99_low": ret_ci99[0],
                    "ret_ci99_high": ret_ci99[1],
                    "annualized_sharpe": sharpe_pt,
                    "sharpe_ci95_low": sh_ci95[0],
                    "sharpe_ci95_high": sh_ci95[1],
                    "sharpe_ci99_low": sh_ci99[0],
                    "sharpe_ci99_high": sh_ci99[1],
                    "mean_daily_ic": entry["mean_daily_ic"],
                    "ic_ci95_low": entry["mean_daily_ic_ci95"][0],
                    "ic_ci95_high": entry["mean_daily_ic_ci95"][1],
                    "ic_ci99_low": entry["mean_daily_ic_ci99"][0],
                    "ic_ci99_high": entry["mean_daily_ic_ci99"][1],
                }
            )

        out: dict[str, Any] = {
            "block_length": b,
            "n_boot": m,
            "seed": s,
            "n_obs": n_obs,
            "strategies": ret_cols,
            "results": results,
            "summary_table": pd.DataFrame(summary_rows).set_index("strategy"),
        }
        if return_distributions:
            dists: dict[str, Any] = {
                "mean_daily_return": pd.DataFrame(mean_ret_dist, columns=ret_cols),
                "annualized_sharpe": pd.DataFrame(sharpe_dist, columns=ret_cols),
            }
            if mean_ic_dist is not None:
                dists["mean_daily_ic"] = pd.DataFrame(mean_ic_dist, columns=ic_cols)
            out["distributions"] = dists
        return out

    def run_sensitivity(
        self,
        returns_df: Union[pd.DataFrame, dict[str, pd.Series]],
        ic_df: Optional[Union[pd.DataFrame, dict[str, pd.Series]]] = None,
        block_lengths: Sequence[int] = SENSITIVITY_BLOCK_LENGTHS,
    ) -> dict[int, dict[str, Any]]:
        """Execute Circular Block Bootstrap across primary (b=5) and sensitivity (10, 21) blocks."""
        return {
            int(blk): self.run(returns_df, ic_df=ic_df, block_length=int(blk))
            for blk in block_lengths
        }
