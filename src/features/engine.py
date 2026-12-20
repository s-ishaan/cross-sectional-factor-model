"""
Multi-Factor Feature Engineering & Cross-Sectional Normalization Engine.

Computes cumulative total return indices and the exact Phase 3.5 5-factor set
at date t close on the actual market trading calendar:
    1. mom_12_1:     12-1 Momentum (compounded return t-251 to t-21, min 200 valid days)
    2. rev_1m:       1-Month Reversal (compounded return t-20 to t, min 18 valid days)
    3. vol_63d:      63-Day Realized Volatility (annualized sample std, K >= 50)
    4. beta_252d:    252-Day Market-Model Beta vs crsp.dsi.vwretd (paired K >= 200)
    5. turnover_21d: 21-Day Share Turnover (mean of vol / (shrout * 1000), min 18 valid days)

Applies daily cross-sectional MAD winsorization (median +/- 5 * 1.4826 * MAD_t,
with 1%/99% quantile fallback only when MAD_t == 0), cross-sectional z-scoring,
and mean imputation (z = 0, the cross-sectional mean) with binary missingness indicator columns.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_FACTOR_COLUMNS: tuple[str, ...] = (
    "mom_12_1",
    "rev_1m",
    "vol_63d",
    "beta_252d",
    "turnover_21d",
)

DEFAULT_MISSING_INDICATOR_COLUMNS: tuple[str, ...] = tuple(
    f"{col}_missing" for col in DEFAULT_FACTOR_COLUMNS
)


class CrossSectionalFeatureEngine:
    """Vectorized 5-factor feature engineering and cross-sectional normalization."""

    CUM_RET_COL: str = "cum_ret_index"
    RAW_FACTOR_COLS: tuple[str, ...] = DEFAULT_FACTOR_COLUMNS
    MISSING_INDICATOR_COLS: tuple[str, ...] = DEFAULT_MISSING_INDICATOR_COLUMNS

    MOM_12_1_WINDOW: int = 231       # t-251 to t-21 inclusive (231 trading days)
    MOM_12_1_SKIP: int = 21          # skip t-20 to t
    MOM_12_1_MIN_DAYS: int = 200

    REV_1M_WINDOW: int = 21          # t-20 to t inclusive (21 trading days)
    REV_1M_MIN_DAYS: int = 18

    VOL_63D_WINDOW: int = 63
    VOL_63D_MIN_DAYS: int = 50

    BETA_252D_WINDOW: int = 252
    BETA_252D_MIN_DAYS: int = 200

    TURNOVER_21D_WINDOW: int = 21
    TURNOVER_21D_MIN_DAYS: int = 18

    TRADING_DAYS_PER_YEAR: float = 252.0
    DEFAULT_MAD_K: float = 5.0
    DEFAULT_MAD_SCALE: float = 1.4826

    def __init__(
        self,
        ret_col: str = "ret_adj",
        prc_col: str = "prc",
        vol_col: str = "vol",
        shrout_col: str = "shrout",
        mkt_ret_col: str = "vwretd",
        cum_ret_col: str = CUM_RET_COL,
        df_dsi: Optional[pd.DataFrame] = None,
        initial_index: float = 1.0,
        mad_k: float = DEFAULT_MAD_K,
        mad_scale: float = DEFAULT_MAD_SCALE,
        lower_q: float = 0.01,
        upper_q: float = 0.99,
        min_constituents: int = 2,
        eps: float = 1e-12,
    ) -> None:
        """Initialize the cross-sectional feature engine.

        Args:
            ret_col: Daily delisting-adjusted return column (default: 'ret_adj').
            prc_col: Closing price column (default: 'prc').
            vol_col: Daily share trading volume column (default: 'vol').
            shrout_col: Shares outstanding in thousands column (default: 'shrout').
            mkt_ret_col: Market return column in df_dsi or panel (default: 'vwretd').
            cum_ret_col: Output column name for cumulative total return index.
            df_dsi: Optional CRSP daily index table with ['date', mkt_ret_col].
            initial_index: Starting wealth level I_{i,0} for return accumulation.
            mad_k: MAD clipping multiplier (default: 5.0).
            mad_scale: Consistency constant for Gaussian MAD (default: 1.4826).
            lower_q: Fallback lower quantile when MAD_t == 0 (default: 0.01).
            upper_q: Fallback upper quantile when MAD_t == 0 (default: 0.99).
            min_constituents: Minimum valid observations per date for Z-scoring (default: 2).
            eps: Minimum cross-sectional std / market variance guard (default: 1e-12).
        """
        self._validate_quantiles(lower_q, upper_q)
        if min_constituents < 2:
            raise ValueError("min_constituents must be at least 2 for sample std (ddof=1).")
        if initial_index <= 0.0:
            raise ValueError("initial_index must be strictly positive.")
        if mad_k <= 0.0 or mad_scale <= 0.0:
            raise ValueError("mad_k and mad_scale must be strictly positive.")

        self.ret_col = ret_col
        self.prc_col = prc_col
        self.vol_col = vol_col
        self.shrout_col = shrout_col
        self.mkt_ret_col = mkt_ret_col
        self.cum_ret_col = cum_ret_col
        self.df_dsi = df_dsi.copy() if df_dsi is not None else None
        self.initial_index = float(initial_index)
        self.mad_k = float(mad_k)
        self.mad_scale = float(mad_scale)
        self.lower_q = float(lower_q)
        self.upper_q = float(upper_q)
        self.min_constituents = int(min_constituents)
        self.eps = float(eps)

    @staticmethod
    def _validate_quantiles(lower_q: float, upper_q: float) -> None:
        if not (0.0 <= lower_q < upper_q <= 1.0):
            raise ValueError(
                f"Quantiles must satisfy 0.0 <= lower_q < upper_q <= 1.0; got ({lower_q}, {upper_q})."
            )

    @staticmethod
    def _validate_columns(df: pd.DataFrame, required: Sequence[str], name: str = "DataFrame") -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")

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
            panel = panel.set_index(["date", "permno"])
            return panel, was_multiindex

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
        """Restore MultiIndex or flat column layout matching caller's input format."""
        return panel if was_multiindex else panel.reset_index()

    def _resolve_calendar_and_market(
        self,
        panel: pd.DataFrame,
        df_dsi: Optional[pd.DataFrame] = None,
    ) -> tuple[pd.DatetimeIndex, Optional[pd.Series]]:
        """Build the canonical market trading calendar and aligned vwretd series."""
        dsi = df_dsi if df_dsi is not None else self.df_dsi
        panel_dates = pd.DatetimeIndex(
            pd.to_datetime(panel.index.get_level_values("date").unique())
        )

        mkt_series: Optional[pd.Series] = None
        if dsi is not None and not dsi.empty:
            self._validate_columns(dsi, ["date", self.mkt_ret_col], "df_dsi")
            dsi_clean = dsi[["date", self.mkt_ret_col]].copy()
            dsi_clean["date"] = pd.to_datetime(dsi_clean["date"]).astype("datetime64[ns]")
            dsi_clean[self.mkt_ret_col] = pd.to_numeric(
                dsi_clean[self.mkt_ret_col], errors="coerce"
            ).astype("float64")
            dsi_clean = (
                dsi_clean.dropna(subset=["date"])
                .sort_values("date", kind="mergesort")
                .drop_duplicates(subset=["date"], keep="last")
            )
            cal_dates = pd.DatetimeIndex(
                np.sort(dsi_clean["date"].unique().union(panel_dates) if hasattr(dsi_clean["date"].unique(), "union") else np.union1d(dsi_clean["date"].to_numpy(), panel_dates.to_numpy()))
            )
            mkt_series = (
                dsi_clean.set_index("date")[self.mkt_ret_col]
                .reindex(cal_dates)
                .astype("float64")
            )
        else:
            cal_dates = pd.DatetimeIndex(np.sort(panel_dates.to_numpy()))
            if self.mkt_ret_col in panel.columns:
                mkt_by_date = (
                    pd.to_numeric(panel[self.mkt_ret_col], errors="coerce")
                    .groupby(level="date")
                    .first()
                )
                mkt_series = mkt_by_date.reindex(cal_dates).astype("float64")

        return cal_dates, mkt_series

    @staticmethod
    def _panel_col_to_wide(
        series: pd.Series,
        cal_dates: pd.DatetimeIndex,
        permnos: pd.Index,
    ) -> pd.DataFrame:
        """Pivot a MultiIndex ['date', 'permno'] Series onto the full calendar x permno grid."""
        numeric = pd.to_numeric(series, errors="coerce").astype("float64")
        wide = numeric.unstack(level="permno")
        return wide.reindex(index=cal_dates, columns=permnos).astype("float64")

    @staticmethod
    def _wide_to_panel_series(
        wide: pd.DataFrame,
        panel_index: pd.MultiIndex,
        cal_dates: pd.DatetimeIndex,
        permnos: pd.Index,
    ) -> pd.Series:
        """Extract values from a (cal_dates x permnos) matrix back onto panel_index."""
        date_pos = cal_dates.get_indexer(panel_index.get_level_values("date"))
        permno_pos = permnos.get_indexer(panel_index.get_level_values("permno"))
        valid = (date_pos >= 0) & (permno_pos >= 0)
        out = np.full(len(panel_index), np.nan, dtype="float64")
        arr = wide.to_numpy(dtype="float64")
        out[valid] = arr[date_pos[valid], permno_pos[valid]]
        return pd.Series(out, index=panel_index, dtype="float64")

    @staticmethod
    def _rolling_compounded_return(
        ret_wide: pd.DataFrame,
        window: int,
        min_periods: int,
    ) -> pd.DataFrame:
        """Compute rolling compounded return prod(1 + R) - 1 requiring min_periods valid days."""
        valid = ret_wide.notna()
        valid_count = valid.astype("float64").rolling(window=window, min_periods=1).sum()
        wipeout = (
            (ret_wide <= -1.0)
            .fillna(False)
            .astype("float64")
            .rolling(window=window, min_periods=1)
            .sum()
            > 0.0
        )
        safe_ret = ret_wide.where(ret_wide > -1.0)
        sum_log = np.log1p(safe_ret).rolling(window=window, min_periods=1).sum()
        comp = np.expm1(sum_log)
        comp = comp.where(~wipeout, -1.0)
        return comp.where(valid_count >= float(min_periods))

    def compute_cumulative_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Construct continuous cumulative total return index I_{i,t} per permno.

        Note: Retained for downstream wealth-ratio / adapter diagnostics; missing daily
        returns are treated as 0.0 only inside cum_ret_index, never in the 5 raw factors.
        """
        panel, was_multiindex = self._normalize_panel(df)
        self._validate_columns(panel, [self.ret_col], "Input DataFrame")

        if panel.empty:
            panel[self.cum_ret_col] = pd.Series(dtype="float64", index=panel.index)
            return self._restore_format(panel, was_multiindex)

        ret_series = pd.to_numeric(panel[self.ret_col], errors="coerce").astype("float64")
        gross_ret = 1.0 + ret_series.fillna(0.0)
        panel[self.cum_ret_col] = (
            self.initial_index * gross_ret.groupby(level="permno", sort=False).cumprod()
        )
        return self._restore_format(panel, was_multiindex)

    def compute_raw_factors(
        self,
        df: pd.DataFrame,
        df_dsi: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compute the exact 5-factor set at date t close on the trading calendar.

        Computed columns:
            - mom_12_1:     compounded return from t-251 to t-21 (min 200 valid days)
            - rev_1m:       compounded return from t-20 to t (min 18 valid days)
            - vol_63d:      annualized sample std over trailing 63 days (K >= 50)
            - beta_252d:    252-day OLS slope vs crsp.dsi.vwretd (paired K >= 200)
            - turnover_21d: 21-day mean of vol / (shrout * 1000) (min 18 valid days)
        """
        panel, was_multiindex = self._normalize_panel(df)
        self._validate_columns(
            panel,
            [self.ret_col, self.prc_col, self.vol_col, self.shrout_col],
            "Input DataFrame",
        )

        if panel.empty:
            if self.cum_ret_col not in panel.columns:
                panel[self.cum_ret_col] = pd.Series(dtype="float64", index=panel.index)
            for col in self.RAW_FACTOR_COLS:
                panel[col] = pd.Series(dtype="float64", index=panel.index)
            return self._restore_format(panel, was_multiindex)

        if self.cum_ret_col not in panel.columns:
            panel_with_cum, _ = self._normalize_panel(self.compute_cumulative_returns(panel))
            panel[self.cum_ret_col] = panel_with_cum[self.cum_ret_col]

        cal_dates, mkt_series = self._resolve_calendar_and_market(panel, df_dsi=df_dsi)
        permnos = pd.Index(np.sort(panel.index.get_level_values("permno").unique()), name="permno")

        ret_wide = self._panel_col_to_wide(panel[self.ret_col], cal_dates, permnos)
        vol_wide = self._panel_col_to_wide(panel[self.vol_col], cal_dates, permnos)
        shrout_wide = self._panel_col_to_wide(panel[self.shrout_col], cal_dates, permnos)

        # 1. 12-1 Momentum: t-251 to t-21 (231 trading days, min 200 valid days)
        mom_12_1_wide = self._rolling_compounded_return(
            ret_wide,
            window=self.MOM_12_1_WINDOW,
            min_periods=self.MOM_12_1_MIN_DAYS,
        ).shift(self.MOM_12_1_SKIP)

        # 2. 1-Month Reversal: t-20 to t (21 trading days, min 18 valid days)
        rev_1m_wide = self._rolling_compounded_return(
            ret_wide,
            window=self.REV_1M_WINDOW,
            min_periods=self.REV_1M_MIN_DAYS,
        )

        # 3. 63-Day Realized Volatility: annualized sample std (ddof=1), K >= 50
        vol_63d_wide = (
            ret_wide.rolling(
                window=self.VOL_63D_WINDOW,
                min_periods=self.VOL_63D_MIN_DAYS,
            ).std(ddof=1)
            * np.sqrt(self.TRADING_DAYS_PER_YEAR)
        )

        # 4. Market-Model Beta: 252-day rolling OLS slope vs vwretd, paired K >= 200
        if mkt_series is not None:
            mkt_wide = pd.DataFrame(
                np.repeat(mkt_series.to_numpy(dtype="float64")[:, None], len(permnos), axis=1),
                index=cal_dates,
                columns=permnos,
                dtype="float64",
            )
            valid_pair = ret_wide.notna() & mkt_wide.notna()
            r_p = ret_wide.where(valid_pair)
            m_p = mkt_wide.where(valid_pair)

            k_pair = (
                valid_pair.astype("float64")
                .rolling(window=self.BETA_252D_WINDOW, min_periods=self.BETA_252D_MIN_DAYS)
                .sum()
            )
            sum_x = m_p.rolling(
                window=self.BETA_252D_WINDOW, min_periods=self.BETA_252D_MIN_DAYS
            ).sum()
            sum_y = r_p.rolling(
                window=self.BETA_252D_WINDOW, min_periods=self.BETA_252D_MIN_DAYS
            ).sum()
            sum_xx = (m_p**2).rolling(
                window=self.BETA_252D_WINDOW, min_periods=self.BETA_252D_MIN_DAYS
            ).sum()
            sum_xy = (m_p * r_p).rolling(
                window=self.BETA_252D_WINDOW, min_periods=self.BETA_252D_MIN_DAYS
            ).sum()

            var_x_num = sum_xx - (sum_x**2) / k_pair
            cov_xy_num = sum_xy - (sum_x * sum_y) / k_pair
            beta_252d_wide = cov_xy_num / var_x_num.where(var_x_num > self.eps)
        else:
            logger.warning(
                "No market return ('%s' / df_dsi) provided; beta_252d will be NaN.",
                self.mkt_ret_col,
            )
            beta_252d_wide = pd.DataFrame(np.nan, index=cal_dates, columns=permnos, dtype="float64")

        # 5. 21-Day Share Turnover: 21-day mean of vol / (shrout * 1000), min 18 valid days
        valid_vol = vol_wide.where(vol_wide >= 0.0)
        valid_shrout = shrout_wide.where(shrout_wide > 0.0)
        daily_to_wide = valid_vol / (valid_shrout * 1000.0)
        turnover_21d_wide = daily_to_wide.rolling(
            window=self.TURNOVER_21D_WINDOW,
            min_periods=self.TURNOVER_21D_MIN_DAYS,
        ).mean()

        wide_map = {
            "mom_12_1": mom_12_1_wide,
            "rev_1m": rev_1m_wide,
            "vol_63d": vol_63d_wide,
            "beta_252d": beta_252d_wide,
            "turnover_21d": turnover_21d_wide,
        }
        for col, wide in wide_map.items():
            panel[col] = self._wide_to_panel_series(wide, panel.index, cal_dates, permnos)

        return self._restore_format(panel, was_multiindex)

    def _resolve_factor_cols(
        self, panel: pd.DataFrame, factor_cols: Optional[Sequence[str]]
    ) -> list[str]:
        if factor_cols is None:
            cols = [c for c in self.RAW_FACTOR_COLS if c in panel.columns]
            if not cols:
                raise ValueError(
                    "No default raw factor columns found in DataFrame; pass factor_cols explicitly "
                    "or run compute_raw_factors() first."
                )
            return cols
        cols = list(factor_cols)
        self._validate_columns(panel, cols, "Input DataFrame")
        return cols

    def _winsorize_mad_series(self, s: pd.Series, lq: float, uq: float) -> pd.Series:
        valid = s.dropna()
        if valid.empty:
            return s
        med = float(valid.median())
        mad = float((valid - med).abs().median())
        if np.isfinite(mad) and mad > 0.0:
            half_width = self.mad_k * self.mad_scale * mad
            return s.clip(lower=med - half_width, upper=med + half_width)
        lo = float(valid.quantile(lq))
        hi = float(valid.quantile(uq))
        return s.clip(lower=lo, upper=hi)

    def winsorize_cross_section(
        self,
        df: pd.DataFrame,
        factor_cols: Optional[Sequence[str]] = None,
        lower_q: Optional[float] = None,
        upper_q: Optional[float] = None,
    ) -> pd.DataFrame:
        """Apply daily cross-sectional MAD winsorization (median +/- 5 * 1.4826 * MAD_t).

        Falls back to [Q_t(lower_q), Q_t(upper_q)] (default 1%/99%) strictly on dates
        where MAD_t == 0.
        """
        lq = self.lower_q if lower_q is None else float(lower_q)
        uq = self.upper_q if upper_q is None else float(upper_q)
        self._validate_quantiles(lq, uq)

        panel, was_multiindex = self._normalize_panel(df)
        cols = self._resolve_factor_cols(panel, factor_cols)

        if panel.empty or not cols:
            return self._restore_format(panel, was_multiindex)

        dates = panel.index.get_level_values("date")
        for col in cols:
            numeric = pd.to_numeric(panel[col], errors="coerce").astype("float64")
            # Vectorised: per-date median and MAD, then one clip. Dates with MAD == 0 fall back
            # to the per-date quantile rule exactly as in _winsorize_mad_series.
            med = numeric.groupby(dates, sort=False).transform("median")
            mad = (numeric - med).abs().groupby(dates, sort=False).transform("median")
            half = self.mad_k * self.mad_scale * mad
            ok = np.isfinite(mad.to_numpy()) & (mad.to_numpy() > 0.0)
            out = numeric.clip(lower=(med - half).where(ok), upper=(med + half).where(ok))
            fallback_dates = pd.Index(dates[~ok & numeric.notna().to_numpy()]).unique()
            if len(fallback_dates):
                rows = dates.isin(fallback_dates)
                out[rows] = (
                    numeric[rows].groupby(dates[rows], sort=False)
                    .transform(self._winsorize_mad_series, lq=lq, uq=uq)
                )
            panel[col] = out.astype("float64")

        return self._restore_format(panel, was_multiindex)

    def standardize_cross_section(
        self,
        df: pd.DataFrame,
        factor_cols: Optional[Sequence[str]] = None,
        min_constituents: Optional[int] = None,
        impute_missing: bool = True,
        add_missing_indicators: bool = True,
    ) -> pd.DataFrame:
        """Apply point-in-time cross-sectional Z-score standardization per date.

        Produces `<col>_z` columns (with missing observations imputed to cross-sectional
        z = 0.0, the cross-sectional mean, when impute_missing=True) and binary `<col>_missing` indicators
        (0.0/1.0) reflecting missingness in the input factor column prior to imputation.
        """
        min_obs = self.min_constituents if min_constituents is None else int(min_constituents)
        if min_obs < 2:
            raise ValueError("min_constituents must be at least 2 for sample std (ddof=1).")

        panel, was_multiindex = self._normalize_panel(df)
        cols = self._resolve_factor_cols(panel, factor_cols)
        z_cols = [f"{col}_z" for col in cols]
        miss_cols = [f"{col}_missing" for col in cols]

        if panel.empty or not cols:
            for z_col in z_cols:
                panel[z_col] = pd.Series(dtype="float64", index=panel.index)
            if add_missing_indicators:
                for m_col in miss_cols:
                    panel[m_col] = pd.Series(dtype="float64", index=panel.index)
            return self._restore_format(panel, was_multiindex)

        numeric_factors = panel[cols].apply(pd.to_numeric, errors="coerce").astype("float64")
        if add_missing_indicators:
            for col, m_col in zip(cols, miss_cols):
                panel[m_col] = numeric_factors[col].isna().astype("float64")

        grouped = numeric_factors.groupby(level="date", sort=False)
        means = grouped.transform("mean")
        stds = grouped.transform("std", ddof=1)
        counts = grouped.transform("count")

        valid_cs = (counts >= min_obs) & (stds > self.eps) & stds.notna()
        z_values = (numeric_factors - means).div(stds.where(valid_cs))
        z_values.columns = z_cols

        if impute_missing:
            z_values = z_values.fillna(0.0)

        panel[z_cols] = z_values
        return self._restore_format(panel, was_multiindex)

    def generate_feature_panel(
        self,
        df: pd.DataFrame,
        df_dsi: Optional[pd.DataFrame] = None,
        factor_cols: Optional[Sequence[str]] = None,
        lower_q: Optional[float] = None,
        upper_q: Optional[float] = None,
        min_constituents: Optional[int] = None,
        impute_missing: bool = True,
        add_missing_indicators: bool = True,
        dropna_z: bool = False,
    ) -> pd.DataFrame:
        """Execute full 5-factor engineering, MAD winsorization, Z-scoring, and imputation.

        Retains unclipped raw factors alongside `<factor>_z` and `<factor>_missing` columns.
        """
        panel, was_multiindex = self._normalize_panel(df)
        panel, _ = self._normalize_panel(self.compute_raw_factors(panel, df_dsi=df_dsi))

        cols = self._resolve_factor_cols(panel, factor_cols)
        z_cols = [f"{col}_z" for col in cols]
        miss_cols = [f"{col}_missing" for col in cols]

        winsorized, _ = self._normalize_panel(
            self.winsorize_cross_section(panel, factor_cols=cols, lower_q=lower_q, upper_q=upper_q)
        )
        standardized, _ = self._normalize_panel(
            self.standardize_cross_section(
                winsorized,
                factor_cols=cols,
                min_constituents=min_constituents,
                impute_missing=impute_missing,
                add_missing_indicators=add_missing_indicators,
            )
        )
        panel[z_cols] = standardized[z_cols]
        if add_missing_indicators:
            panel[miss_cols] = standardized[miss_cols]

        if dropna_z and z_cols:
            panel = panel.dropna(subset=z_cols)

        return self._restore_format(panel, was_multiindex)
