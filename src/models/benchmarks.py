"""
Phase 3.5 Linear, Heuristic, and Cap-Weighted Universe Benchmarks.

Provides:
    1. StandaloneMomentumBenchmark: scores directly by raw 12-1 momentum (mom_12_1).
    2. AlignedFiveFactorHeuristic:
           z(mom_12_1) - z(rev_1m) - z(vol_63d) - z(beta_252d) - z(turnover_21d)
    3. CapWeightedUniverseBenchmark: Top-500 capitalization-weighted benchmark
       return series using lagged (t-1 close) market capitalization weights.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.models.walk_forward import WalkForwardModelEngine


class StandaloneMomentumBenchmark:
    """Benchmark scoring cross-sections directly by 12-1 momentum (mom_12_1)."""

    def __init__(
        self,
        factor_col: str = "mom_12_1",
        target_col: str = "fwd_ret_5d",
    ) -> None:
        self.factor_col = factor_col
        self.target_col = target_col

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce prediction panel MultiIndexed by ['date', 'permno']."""
        panel = WalkForwardModelEngine._normalize_panel(df)
        if self.factor_col not in panel.columns:
            raise ValueError(f"Column '{self.factor_col}' not found in DataFrame.")

        scores = pd.to_numeric(panel[self.factor_col], errors="coerce").astype("float64")
        valid_mask = scores.notna()
        out = pd.DataFrame({"pred": scores.loc[valid_mask]}, index=panel.index[valid_mask])
        if self.target_col in panel.columns:
            out["actual"] = pd.to_numeric(
                panel.loc[valid_mask, self.target_col], errors="coerce"
            ).astype("float64")
        out["predicted_rank"] = (
            out.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        return out.sort_index()


class AlignedFiveFactorHeuristic:
    """Composite equal-weighted heuristic: z(Mom) - z(Rev) - z(Vol) - z(Beta) - z(TO)."""

    def __init__(
        self,
        mom_col: str = "mom_12_1_z",
        rev_col: str = "rev_1m_z",
        vol_col: str = "vol_63d_z",
        beta_col: str = "beta_252d_z",
        to_col: str = "turnover_21d_z",
        target_col: str = "fwd_ret_5d",
    ) -> None:
        self.mom_col = mom_col
        self.rev_col = rev_col
        self.vol_col = vol_col
        self.beta_col = beta_col
        self.to_col = to_col
        self.target_col = target_col

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute composite heuristic score and cross-sectional percentile rank."""
        panel = WalkForwardModelEngine._normalize_panel(df)
        required = [self.mom_col, self.rev_col, self.vol_col, self.beta_col, self.to_col]
        missing = [c for c in required if c not in panel.columns]
        if missing:
            raise ValueError(f"DataFrame is missing required heuristic columns: {missing}")

        mom = pd.to_numeric(panel[self.mom_col], errors="coerce").astype("float64")
        rev = pd.to_numeric(panel[self.rev_col], errors="coerce").astype("float64")
        vol = pd.to_numeric(panel[self.vol_col], errors="coerce").astype("float64")
        beta = pd.to_numeric(panel[self.beta_col], errors="coerce").astype("float64")
        to = pd.to_numeric(panel[self.to_col], errors="coerce").astype("float64")

        score = mom - rev - vol - beta - to
        valid_mask = score.notna()
        out = pd.DataFrame({"pred": score.loc[valid_mask]}, index=panel.index[valid_mask])
        if self.target_col in panel.columns:
            out["actual"] = pd.to_numeric(
                panel.loc[valid_mask, self.target_col], errors="coerce"
            ).astype("float64")
        out["predicted_rank"] = (
            out.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        return out.sort_index()


class CapWeightedUniverseBenchmark:
    """Computes daily Top-500 capitalization-weighted universe benchmark returns.

    Uses strictly lagged (t-1 close) market capitalization |prc| * shrout * 1000
    within the active universe to weight day-t delisting-adjusted total returns
    without lookahead.
    """

    def __init__(
        self,
        prc_col: str = "prc",
        shrout_col: str = "shrout",
        ret_col: str = "ret_adj",
        fallback_ret_col: str = "ret",
    ) -> None:
        self.prc_col = prc_col
        self.shrout_col = shrout_col
        self.ret_col = ret_col
        self.fallback_ret_col = fallback_ret_col

    def compute_returns(
        self,
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Compute daily cap-weighted return series indexed by date."""
        panel = WalkForwardModelEngine._normalize_panel(df)
        ret_col = (
            self.ret_col
            if self.ret_col in panel.columns
            else (self.fallback_ret_col if self.fallback_ret_col in panel.columns else None)
        )
        if ret_col is None:
            raise ValueError(
                f"Neither '{self.ret_col}' nor '{self.fallback_ret_col}' found in DataFrame."
            )
        for col in (self.prc_col, self.shrout_col):
            if col not in panel.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")

        prc = pd.to_numeric(panel[self.prc_col], errors="coerce").abs().astype("float64")
        shrout = pd.to_numeric(panel[self.shrout_col], errors="coerce").astype("float64")
        ret = pd.to_numeric(panel[ret_col], errors="coerce").astype("float64")

        mkt_cap = (prc * shrout.where(shrout > 0.0) * 1000.0).astype("float64")
        cal_dates = pd.DatetimeIndex(np.sort(panel.index.get_level_values("date").unique()))
        permnos = pd.Index(np.sort(panel.index.get_level_values("permno").unique()), name="permno")

        cap_wide = mkt_cap.unstack(level="permno").reindex(index=cal_dates, columns=permnos)
        ret_wide = ret.unstack(level="permno").reindex(index=cal_dates, columns=permnos)

        lag_cap = cap_wide.shift(1)
        valid = lag_cap.notna() & (lag_cap > 0.0) & ret_wide.notna()
        lag_cap_valid = lag_cap.where(valid, 0.0)
        total_cap = lag_cap_valid.sum(axis=1)
        n_constituents = valid.sum(axis=1)

        weighted_ret = (lag_cap_valid * ret_wide.where(valid, 0.0)).sum(axis=1)
        cap_ret = weighted_ret / total_cap.where(total_cap > 0.0)

        out = pd.DataFrame(
            {
                "cap_weighted_return": cap_ret.astype("float64"),
                "n_constituents": n_constituents.astype("int64"),
                "total_lagged_mkt_cap": total_cap.astype("float64"),
            },
            index=cal_dates,
        )
        out.index.name = "date"
        out = out.dropna(subset=["cap_weighted_return"])
        if start_date is not None:
            out = out.loc[out.index >= pd.Timestamp(start_date)]
        if end_date is not None:
            out = out.loc[out.index <= pd.Timestamp(end_date)]
        return out
