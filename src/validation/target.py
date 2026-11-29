"""
Non-Anticipatory Continuous Forward Return Target Formulation Module.

Constructs execution-lagged continuous 5-trading-day forward returns
(signal at close t -> enter at close t+1 -> exit at close t+6) on the actual
market trading calendar:
    y_{i,t} = prod_{j=2..6}(1 + R_{i,t+j}) - 1

Entry and delisting rule:
    - A security must be active at t+1 close (and not delisted on or before t+1)
      to have a valid target.
    - If a security delists on t+2..t+6, its delisting-adjusted total return R_total
      is compounded on dlstdt and it holds 0% cash through t+6.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


class ForwardReturnTargetBuilder:
    """Builds non-anticipatory continuous forward returns on the trading calendar."""

    DEFAULT_HOLDING_PERIOD: int = 5
    DEFAULT_EXECUTION_LAG: int = 1
    DEFAULT_RET_COL: str = "ret_adj"
    FALLBACK_RET_COL: str = "ret"
    DEFAULT_TARGET_COL: str = "fwd_ret_5d"

    def __init__(
        self,
        holding_period: int = DEFAULT_HOLDING_PERIOD,
        execution_lag: int = DEFAULT_EXECUTION_LAG,
        ret_col: str = DEFAULT_RET_COL,
        df_dsi: Optional[pd.DataFrame] = None,
    ) -> None:
        """Initialize the continuous forward return target builder.

        Args:
            holding_period: Forward holding horizon h in trading days (default: 5).
            execution_lag: Trading days between signal close and execution close
                (default: 1, executing at t+1 close).
            ret_col: Daily delisting-adjusted return column (default: 'ret_adj',
                falling back to 'ret' if absent).
            df_dsi: Optional CRSP daily index DataFrame providing canonical market
                trading calendar dates.
        """
        if holding_period < 1:
            raise ValueError("holding_period must be >= 1.")
        if execution_lag < 0:
            raise ValueError("execution_lag must be >= 0.")

        self.holding_period = int(holding_period)
        self.execution_lag = int(execution_lag)
        self.ret_col = ret_col
        self.df_dsi = df_dsi.copy() if df_dsi is not None else None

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
        return panel if was_multiindex else panel.reset_index()

    def _resolve_ret_col(self, panel: pd.DataFrame, ret_col: Optional[str]) -> str:
        col = self.ret_col if ret_col is None else ret_col
        if col in panel.columns:
            return col
        if col == self.DEFAULT_RET_COL and self.FALLBACK_RET_COL in panel.columns:
            return self.FALLBACK_RET_COL
        raise ValueError(
            f"Daily return column '{col}' not found in DataFrame."
        )

    def _resolve_calendar(
        self, panel: pd.DataFrame, df_dsi: Optional[pd.DataFrame]
    ) -> pd.DatetimeIndex:
        dsi = df_dsi if df_dsi is not None else self.df_dsi
        panel_dates = pd.to_datetime(panel.index.get_level_values("date").unique())
        if dsi is not None and not dsi.empty:
            if "date" not in dsi.columns:
                raise ValueError("df_dsi must contain a 'date' column.")
            dsi_dates = pd.to_datetime(dsi["date"].dropna().unique())
            return pd.DatetimeIndex(np.sort(np.union1d(dsi_dates.to_numpy(), panel_dates.to_numpy())))
        return pd.DatetimeIndex(np.sort(panel_dates.to_numpy()))

    @staticmethod
    def _wide_to_panel_series(
        wide: pd.DataFrame,
        panel_index: pd.MultiIndex,
        cal_dates: pd.DatetimeIndex,
        permnos: pd.Index,
    ) -> pd.Series:
        date_pos = cal_dates.get_indexer(panel_index.get_level_values("date"))
        permno_pos = permnos.get_indexer(panel_index.get_level_values("permno"))
        valid = (date_pos >= 0) & (permno_pos >= 0)
        out = np.full(len(panel_index), np.nan, dtype="float64")
        arr = wide.to_numpy(dtype="float64")
        out[valid] = arr[date_pos[valid], permno_pos[valid]]
        return pd.Series(out, index=panel_index, dtype="float64")

    def compute_forward_returns(
        self,
        df: pd.DataFrame,
        holding_period: Optional[int] = None,
        execution_lag: Optional[int] = None,
        ret_col: Optional[str] = None,
        df_dsi: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compute continuous calendar-aligned forward returns y_{i,t}.

        Implements:
            y_{i,t} = prod_{j=lag+1 .. lag+h}(1 + R_{i,t+j}) - 1

        Entry & delisting semantics:
            - Security must be active at t + execution_lag close (and not delisted on or
              before t + execution_lag) for y_{i,t} to be valid.
            - If the security delists during (t + lag + 1 .. t + lag + h), its final
              delisting-adjusted R_total is compounded on its delisting date and missing
              subsequent days through t + lag + h earn 0% cash return.
            - If t + lag + h extends past the market calendar, y_{i,t} is NaN.
        """
        h = self.holding_period if holding_period is None else int(holding_period)
        lag = self.execution_lag if execution_lag is None else int(execution_lag)
        if h < 1:
            raise ValueError("holding_period must be >= 1.")
        if lag < 0:
            raise ValueError("execution_lag must be >= 0.")

        panel, was_multiindex = self._normalize_panel(df)
        out_col = f"fwd_ret_{h}d"

        if panel.empty:
            panel[out_col] = pd.Series(dtype="float64", index=panel.index)
            return self._restore_format(panel, was_multiindex)

        resolved_ret_col = self._resolve_ret_col(panel, ret_col)
        cal_dates = self._resolve_calendar(panel, df_dsi=df_dsi)
        permnos = pd.Index(np.sort(panel.index.get_level_values("permno").unique()), name="permno")

        ret_series = pd.to_numeric(panel[resolved_ret_col], errors="coerce").astype("float64")
        ret_wide = ret_series.unstack(level="permno").reindex(index=cal_dates, columns=permnos)

        # Active presence at each calendar date (row exists in panel and ret is finite)
        active_wide = ret_wide.notna().astype("float64")
        if "is_delisting_day" in panel.columns:
            delist_series = panel["is_delisting_day"].fillna(False).astype("bool")
            delist_wide = (
                delist_series.unstack(level="permno")
                .reindex(index=cal_dates, columns=permnos)
                .fillna(False)
                .astype("float64")
            )
            delist_cumsum = delist_wide.cumsum(axis=0)
            entry_not_delisted = (delist_wide.shift(-lag).fillna(0.0) == 0.0) & (
                delist_cumsum.shift(-lag).fillna(0.0) == delist_cumsum
            )
        else:
            entry_not_delisted = pd.DataFrame(True, index=cal_dates, columns=permnos, dtype="bool")

        # Require stock to be active at entry close t + lag
        entry_valid = (active_wide.shift(-lag).fillna(0.0) == 1.0) & entry_not_delisted

        # Require full t + lag + h horizon to exist on the market trading calendar
        n_cal = len(cal_dates)
        horizon_exists_row = np.arange(n_cal) + lag + h < n_cal
        horizon_exists = pd.DataFrame(
            np.repeat(horizon_exists_row[:, None], len(permnos), axis=1),
            index=cal_dates,
            columns=permnos,
            dtype="bool",
        )

        # Compound returns over j = lag+1 .. lag+h; missing/post-delisting days earn 0% cash
        gross = pd.DataFrame(1.0, index=cal_dates, columns=permnos, dtype="float64")
        for j in range(lag + 1, lag + h + 1):
            step_ret = ret_wide.shift(-j).fillna(0.0)
            gross = gross * (1.0 + step_ret)

        fwd_wide = (gross - 1.0).where(entry_valid & horizon_exists)
        panel[out_col] = self._wide_to_panel_series(fwd_wide, panel.index, cal_dates, permnos)

        return self._restore_format(panel, was_multiindex)

    def build_target_panel(
        self,
        df: pd.DataFrame,
        holding_period: Optional[int] = None,
        execution_lag: Optional[int] = None,
        ret_col: Optional[str] = None,
        df_dsi: Optional[pd.DataFrame] = None,
        dropna: bool = False,
    ) -> pd.DataFrame:
        """Build continuous forward return targets without ordinal quantile discretization."""
        h = self.holding_period if holding_period is None else int(holding_period)
        panel_out = self.compute_forward_returns(
            df,
            holding_period=h,
            execution_lag=execution_lag,
            ret_col=ret_col,
            df_dsi=df_dsi,
        )
        target_col = f"fwd_ret_{h}d"
        if dropna:
            panel_out = panel_out.dropna(subset=[target_col])
        return panel_out
