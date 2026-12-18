"""
Quantile Portfolio Allocation Engine (Option B Long-Short & Long-Only).

Maps cross-sectional alpha predictions into equal-weighted quantile portfolios:
    - Primary num_quantiles = 5 (with q = 10 sensitivity support).
    - Option B Long-Short (100% Gross Exposure): +50% Long (top quantile) /
      -50% Short (bottom quantile), denominator = Total Equity (NAV = 1.0),
      producing daily spread 0.5 * (R_L - R_S).
    - Long-Only Top Quintile: +100% Long (top quantile), 0% Short (0 borrow drag).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


class QuantilePortfolioAllocator:
    """Constructs Option B Long-Short or Long-Only quantile portfolios."""

    VALID_MODES: tuple[str, ...] = ("long_short", "long_only")
    VALID_SCHEMES: tuple[str, ...] = ("equal",)
    VALID_TIE_BREAKS: tuple[str, ...] = ("permno", "split")

    def __init__(
        self,
        num_quantiles: int = 5,
        top_quantile: Optional[int] = None,
        bottom_quantile: int = 0,
        mode: str = "long_short",
        weighting_scheme: str = "equal",
        signal_col: Optional[str] = None,
        gross_leverage: float = 1.0,
        tie_break: str = "permno",
    ) -> None:
        """Initialize the quantile portfolio allocator.

        Args:
            num_quantiles: Number of cross-sectional quantile buckets (default: 5).
            top_quantile: Long bucket index in [0, num_quantiles - 1]. Defaults to
                num_quantiles - 1.
            bottom_quantile: Short bucket index in [0, num_quantiles - 1] (default: 0).
            mode: Portfolio construction mode: 'long_short' (Option B: +50% L / -50% S)
                or 'long_only' (+100% L / 0% S).
            weighting_scheme: Intra-leg weighting rule (default: 'equal').
            signal_col: Explicit prediction column name. When None, selects
                'predicted_rank' if present, falling back to 'pred'.
            gross_leverage: Total gross exposure sum(|w_t|) (default: 1.0).
            tie_break: How stocks with equal scores at a quantile boundary are treated.
                'permno' (default, used for all reported results): ties are broken by
                row order, i.e. by permno. 'split': every stock in a tied group gets the
                same fractional share of the leg, so identifiers never decide a position.
                With no ties both rules give identical weights; if every score on a day
                is equal, 'split' nets each stock to zero.
        """
        if num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2.")
        resolved_top = (num_quantiles - 1) if top_quantile is None else int(top_quantile)
        resolved_bottom = int(bottom_quantile)

        if not (0 <= resolved_bottom < num_quantiles):
            raise ValueError(
                f"bottom_quantile must be in [0, {num_quantiles - 1}]; got {resolved_bottom}."
            )
        if not (0 <= resolved_top < num_quantiles):
            raise ValueError(
                f"top_quantile must be in [0, {num_quantiles - 1}]; got {resolved_top}."
            )
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}; got '{mode}'.")
        if mode == "long_short" and resolved_top == resolved_bottom:
            raise ValueError("top_quantile and bottom_quantile must be distinct in long_short mode.")
        if weighting_scheme not in self.VALID_SCHEMES:
            raise ValueError(
                f"weighting_scheme must be one of {self.VALID_SCHEMES}; got '{weighting_scheme}'."
            )
        if gross_leverage <= 0.0:
            raise ValueError("gross_leverage must be strictly positive.")
        if tie_break not in self.VALID_TIE_BREAKS:
            raise ValueError(f"tie_break must be one of {self.VALID_TIE_BREAKS}; got '{tie_break}'.")

        self.num_quantiles = int(num_quantiles)
        self.top_quantile = resolved_top
        self.bottom_quantile = resolved_bottom
        self.mode = mode
        self.weighting_scheme = weighting_scheme
        self.signal_col = signal_col
        self.gross_leverage = float(gross_leverage)
        self.tie_break = tie_break

    @staticmethod
    def _normalize_panel(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
        """Normalize input DataFrame into a chronologically sorted ['date', 'permno'] MultiIndex."""
        if isinstance(df.index, pd.MultiIndex) and {"date", "permno"}.issubset(
            set(df.index.names)
        ):
            was_multiindex = True
            panel = df.reset_index()
        elif {"date", "permno"}.issubset(set(df.columns)):
            was_multiindex = False
            panel = df.copy()
        else:
            raise ValueError(
                "Input DataFrame must contain ['date', 'permno'] as MultiIndex levels or columns."
            )

        if panel.empty:
            panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
            panel["permno"] = pd.Series(dtype="int64")
            return panel.set_index(["date", "permno"]), was_multiindex

        panel = panel.dropna(subset=["date", "permno"]).copy()
        panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
        panel["permno"] = pd.to_numeric(panel["permno"], errors="coerce")
        panel = panel.dropna(subset=["permno"]).copy()
        panel["permno"] = panel["permno"].astype("int64")

        if panel.duplicated(subset=["date", "permno"]).any():
            panel = panel.drop_duplicates(subset=["date", "permno"], keep="last")

        panel = panel.set_index(["date", "permno"]).sort_index()
        return panel, was_multiindex

    @staticmethod
    def _restore_format(panel: pd.DataFrame, was_multiindex: bool) -> pd.DataFrame:
        return panel if was_multiindex else panel.reset_index()

    def _resolve_signal_col(
        self, panel: pd.DataFrame, signal_col: Optional[str]
    ) -> str:
        col = self.signal_col if signal_col is None else signal_col
        if col is not None:
            if col not in panel.columns:
                raise ValueError(f"Signal column '{col}' not found in DataFrame.")
            return col
        for candidate in ("predicted_rank", "pred"):
            if candidate in panel.columns:
                return candidate
        raise ValueError(
            "Predictions DataFrame must contain 'predicted_rank' or 'pred', "
            "or signal_col must be specified explicitly."
        )

    @staticmethod
    def _assign_quantiles(series: pd.Series, num_quantiles: int) -> pd.Series:
        valid = series.dropna()
        if len(valid) < num_quantiles:
            return pd.Series(np.nan, index=series.index, dtype="float64")
        ranked = valid.rank(method="first")
        bins = pd.qcut(ranked, q=num_quantiles, labels=False).astype("float64")
        return bins.reindex(series.index)

    def _bucket_shares(self, signal_cs: pd.Series, bucket: int) -> pd.Series:
        """Share of each stock's tied rank positions that fall in `bucket` (tie_break='split').

        Rank positions 1..n are binned exactly as pd.qcut bins rank(method='first'). A group of
        m tied stocks occupies m consecutive positions; each member gets (positions of the group
        inside the bucket) / m. Without ties this is 0 or 1, matching the 'permno' rule.
        """
        valid = signal_cs.dropna()
        n = len(valid)
        shares = pd.Series(0.0, index=signal_cs.index, dtype="float64")
        if n < self.num_quantiles:
            return shares
        bins = pd.qcut(pd.Series(np.arange(1, n + 1, dtype="float64")), q=self.num_quantiles, labels=False).to_numpy()
        in_bucket = (bins == bucket).astype("float64")
        order = np.argsort(valid.to_numpy(), kind="mergesort")
        sorted_vals = valid.to_numpy()[order]
        out = np.empty(n, dtype="float64")
        start = 0
        while start < n:
            end = start
            while end + 1 < n and sorted_vals[end + 1] == sorted_vals[start]:
                end += 1
            out[order[start : end + 1]] = in_bucket[start : end + 1].mean()
            start = end + 1
        shares.loc[valid.index] = out
        return shares

    def _compute_split_weights(self, signal_cs: pd.Series) -> pd.Series:
        long_share = self._bucket_shares(signal_cs, self.top_quantile)
        weights = pd.Series(0.0, index=signal_cs.index, dtype="float64")
        if long_share.sum() <= 0.0:
            return weights
        if self.mode == "long_only":
            return self.gross_leverage * long_share / long_share.sum()
        short_share = self._bucket_shares(signal_cs, self.bottom_quantile)
        if short_share.sum() <= 0.0:
            return weights
        leg = 0.5 * self.gross_leverage
        return leg * long_share / long_share.sum() - leg * short_share / short_share.sum()

    def _compute_date_weights(
        self, signal_cs: pd.Series, quantile_cs: pd.Series
    ) -> pd.Series:
        if self.tie_break == "split":
            return self._compute_split_weights(signal_cs)
        weights = pd.Series(0.0, index=signal_cs.index, dtype="float64")
        long_mask = (quantile_cs == self.top_quantile) & signal_cs.notna()
        n_long = int(long_mask.sum())

        if self.mode == "long_only":
            if n_long == 0:
                return weights
            weights.loc[long_mask] = self.gross_leverage / n_long
            return weights

        short_mask = (quantile_cs == self.bottom_quantile) & signal_cs.notna()
        n_short = int(short_mask.sum())
        if n_long == 0 or n_short == 0:
            return weights

        leg_exposure = 0.5 * self.gross_leverage
        weights.loc[long_mask] = leg_exposure / n_long
        weights.loc[short_mask] = -leg_exposure / n_short
        return weights

    def allocate(
        self,
        predictions_df: pd.DataFrame,
        signal_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Map cross-sectional predictions to Option B Long-Short or Long-Only weights."""
        panel, was_multiindex = self._normalize_panel(predictions_df)

        if panel.empty:
            panel["quantile"] = pd.Series(dtype="float64", index=panel.index)
            panel["weight"] = pd.Series(dtype="float64", index=panel.index)
            return self._restore_format(panel, was_multiindex)

        resolved_col = self._resolve_signal_col(panel, signal_col)
        signals = pd.to_numeric(panel[resolved_col], errors="coerce").astype("float64")

        quantiles = (
            signals.groupby(level="date", sort=False)
            .transform(self._assign_quantiles, num_quantiles=self.num_quantiles)
            .astype("float64")
        )

        weights = pd.Series(0.0, index=panel.index, dtype="float64")
        for _, date_idx in panel.groupby(level="date", sort=False).groups.items():
            weights.loc[date_idx] = self._compute_date_weights(
                signals.loc[date_idx], quantiles.loc[date_idx]
            )

        panel["quantile"] = quantiles
        panel["weight"] = weights
        return self._restore_format(panel, was_multiindex)

    def allocate_matrix(
        self,
        predictions_df: pd.DataFrame,
        signal_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Allocate predictions and return a wide (date x permno) portfolio weight matrix."""
        allocated = self.allocate(predictions_df, signal_col=signal_col)
        panel, _ = self._normalize_panel(allocated)
        if panel.empty:
            return pd.DataFrame(dtype="float64")
        wide = panel["weight"].unstack(level="permno").fillna(0.0).astype("float64")
        wide.index = pd.DatetimeIndex(wide.index, name="date")
        wide.columns.name = "permno"
        return wide.sort_index().sort_index(axis=1)
