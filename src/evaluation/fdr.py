"""
Newey-West HAC Inference & Multiple-Testing FDR Correction Engine.

Implements the pre-specified Phase 3.5 family of M = 5 one-sided upper-tail
hypotheses (H_0: mu <= 0 vs H_A: mu > 0):
    - H_1: Standalone 12-1 Momentum L/S spread > 0
    - H_2: Aligned 5-Factor Heuristic L/S spread > 0
    - H_3: Ridge L/S spread > 0
    - H_4: LightGBM L/S spread > 0
    - H_5: LightGBM Long-Only Top Quintile minus Top-500 Cap-Weighted Universe > 0

Computes Newey-West HAC standard errors (L = 5 Bartlett kernel), one-sided
nominal p-values p_m = 1 - Phi(t_m), Benjamini-Hochberg FDR (q = 0.05) primary
adjusted p-values, and Benjamini-Yekutieli adjusted p-values (sensitivity).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import norm


PRE_SPECIFIED_HYPOTHESES: tuple[tuple[str, str], ...] = (
    ("H_1", "Standalone 12-1 Momentum L/S spread > 0"),
    ("H_2", "Aligned 5-Factor Heuristic L/S spread > 0"),
    ("H_3", "Ridge L/S spread > 0"),
    ("H_4", "LightGBM L/S spread > 0"),
    ("H_5", "LightGBM Long-Only Top Quintile minus Top-500 Cap-Weighted Universe > 0"),
)

DEFAULT_NW_LAGS: int = 5
DEFAULT_FDR_ALPHA: float = 0.05


def compute_newey_west_hac_se(
    series: Union[pd.Series, np.ndarray, Sequence[float]],
    max_lags: int = DEFAULT_NW_LAGS,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    """Compute Newey-West (1987) HAC SE, t-stat, and one-sided upper-tail p-value.

    Uses Bartlett kernel weights w_l = 1 - l / (L + 1) up to max_lags (L = 5)
    and one-sided Gaussian upper-tail p-value p_m = 1 - Phi(t_m).
    """
    if max_lags < 0:
        raise ValueError("max_lags must be >= 0.")

    arr = pd.to_numeric(pd.Series(series), errors="coerce").dropna().to_numpy(dtype="float64")
    n_obs = int(len(arr))
    if n_obs < 2:
        raise ValueError("At least 2 non-NaN observations are required for Newey-West HAC.")

    mu = float(np.mean(arr))
    resid = arr - mu
    gamma_0 = float(np.dot(resid, resid)) / float(n_obs)

    eff_lags = min(int(max_lags), n_obs - 1)
    lrv = gamma_0
    for lag in range(1, eff_lags + 1):
        gamma_l = float(np.dot(resid[lag:], resid[:-lag])) / float(n_obs)
        weight = 1.0 - float(lag) / float(max_lags + 1)
        lrv += 2.0 * weight * gamma_l

    lrv = max(0.0, lrv)
    hac_se = float(np.sqrt(lrv / float(n_obs)))

    if hac_se > 1e-15:
        t_stat = mu / hac_se
        p_value = float(norm.sf(t_stat))
    else:
        t_stat = float("nan")
        p_value = float("nan")

    return {
        "n_obs": n_obs,
        "mean_daily": mu,
        "annualized_mean": mu * float(trading_days_per_year),
        "hac_se": hac_se,
        "long_run_variance": lrv,
        "t_stat": t_stat,
        "p_value": p_value,
    }


def _step_up_fdr(
    p_values: Sequence[float],
    q: float = DEFAULT_FDR_ALPHA,
    dependence_penalty: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Benjamini-Hochberg or Benjamini-Yekutieli step-up adjusted p-values."""
    if not (0.0 < q < 1.0):
        raise ValueError("FDR level q must lie strictly in (0, 1).")

    p_arr = np.asarray(list(p_values), dtype="float64")
    m = len(p_arr)
    if m == 0:
        return np.array([], dtype="float64"), np.array([], dtype=bool)
    if np.any(np.isnan(p_arr)):
        # A hypothesis with no usable test (e.g. a constant series, HAC SE = 0) still counts
        # in the family M but can never be rejected: treat it conservatively as p = 1.
        p_arr = np.where(np.isnan(p_arr), 1.0, p_arr)
    if np.any(~np.isfinite(p_arr)) or np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("All p-values must be finite and in [0.0, 1.0].")

    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype="float64"))) if dependence_penalty else 1.0
    order = np.argsort(p_arr, kind="mergesort")
    sorted_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype="float64")

    raw_adj = (float(m) * c_m / ranks) * sorted_p
    sorted_adj = np.empty(m, dtype="float64")
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        running_min = min(running_min, float(raw_adj[idx]))
        sorted_adj[idx] = running_min

    adj_p = np.empty(m, dtype="float64")
    adj_p[order] = np.clip(sorted_adj, 0.0, 1.0)
    rejected = adj_p <= q
    return adj_p, rejected


def benjamini_hochberg(
    p_values: Sequence[float], q: float = DEFAULT_FDR_ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Benjamini-Hochberg (1995) step-up adjusted p-values and rejections."""
    return _step_up_fdr(p_values, q=q, dependence_penalty=False)


def benjamini_yekutieli(
    p_values: Sequence[float], q: float = DEFAULT_FDR_ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Benjamini-Yekutieli (2001) arbitrary-dependence adjusted p-values."""
    return _step_up_fdr(p_values, q=q, dependence_penalty=True)


class MultipleTestingEvaluator:
    """Evaluates the pre-specified M=5 Phase 3.5 hypotheses with HAC & BH/BY FDR."""

    def __init__(
        self,
        max_lags: int = DEFAULT_NW_LAGS,
        fdr_alpha: float = DEFAULT_FDR_ALPHA,
        trading_days_per_year: int = 252,
    ) -> None:
        if max_lags < 0:
            raise ValueError("max_lags must be >= 0.")
        if not (0.0 < fdr_alpha < 1.0):
            raise ValueError("fdr_alpha must be in (0, 1).")
        self.max_lags = int(max_lags)
        self.fdr_alpha = float(fdr_alpha)
        self.trading_days_per_year = int(trading_days_per_year)

    @staticmethod
    def build_h5_active_spread(
        lgb_long_only_returns: pd.Series,
        cap_weighted_returns: pd.Series,
    ) -> pd.Series:
        """Compute H_5 active return: LightGBM Long-Only minus Top-500 Cap-Weighted."""
        lo = pd.to_numeric(lgb_long_only_returns, errors="coerce").dropna().copy()
        cw = pd.to_numeric(cap_weighted_returns, errors="coerce").dropna().copy()
        lo.index = pd.to_datetime(lo.index).astype("datetime64[ns]")
        cw.index = pd.to_datetime(cw.index).astype("datetime64[ns]")
        common = lo.index.intersection(cw.index).sort_values()
        if common.empty:
            raise ValueError(
                "No overlapping dates between LightGBM Long-Only and Cap-Weighted benchmark."
            )
        spread = (lo.loc[common] - cw.loc[common]).astype("float64")
        spread.name = "H_5"
        return spread

    def evaluate_hypotheses(
        self,
        hypothesis_series: dict[str, pd.Series],
        require_exact_five: bool = True,
        hypothesis_descriptions: Optional[dict[str, str]] = None,
    ) -> pd.DataFrame:
        """Run one-sided Newey-West HAC tests and BH/BY FDR adjustments.

        Args:
            hypothesis_series: Mapping from hypothesis_id ('H_1'..'H_5') to daily
                return/spread Series.
            require_exact_five: When True (default), strictly requires exact keys
                {'H_1', 'H_2', 'H_3', 'H_4', 'H_5'} (M = 5).
            hypothesis_descriptions: Optional custom descriptions when require_exact_five=False.

        Returns:
            DataFrame indexed by hypothesis_id with HAC stats, nominal one-sided p-value,
            BH adjusted p-value/rejection, and BY adjusted p-value/rejection.
        """
        default_desc = dict(PRE_SPECIFIED_HYPOTHESES)
        if hypothesis_descriptions:
            default_desc.update(hypothesis_descriptions)

        if require_exact_five:
            expected_keys = [h_id for h_id, _ in PRE_SPECIFIED_HYPOTHESES]
            if set(hypothesis_series.keys()) != set(expected_keys):
                raise ValueError(
                    f"Pre-specified family requires exact keys {expected_keys}; "
                    f"got {sorted(hypothesis_series.keys())}."
                )
            ordered_keys = expected_keys
        else:
            if not hypothesis_series:
                raise ValueError("hypothesis_series must be non-empty.")
            ordered_keys = list(hypothesis_series.keys())

        rows: list[dict[str, object]] = []
        p_vals: list[float] = []
        for h_id in ordered_keys:
            stats = compute_newey_west_hac_se(
                hypothesis_series[h_id],
                max_lags=self.max_lags,
                trading_days_per_year=self.trading_days_per_year,
            )
            p_vals.append(stats["p_value"])
            rows.append(
                {
                    "hypothesis_id": h_id,
                    "description": default_desc.get(h_id, h_id),
                    "n_obs": int(stats["n_obs"]),
                    "mean_daily": stats["mean_daily"],
                    "annualized_mean": stats["annualized_mean"],
                    "hac_se": stats["hac_se"],
                    "t_stat": stats["t_stat"],
                    "p_value": stats["p_value"],
                }
            )

        bh_adj, bh_rej = benjamini_hochberg(p_vals, q=self.fdr_alpha)
        by_adj, by_rej = benjamini_yekutieli(p_vals, q=self.fdr_alpha)

        df = pd.DataFrame(rows)
        df["bh_adj_p"] = bh_adj
        df["bh_reject"] = bh_rej
        df["by_adj_p"] = by_adj
        df["by_reject"] = by_rej
        return df.set_index("hypothesis_id")
