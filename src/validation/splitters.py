"""
Purged Walk-Forward Cross-Validation & Frozen Regime Schedule Splitters.

Enforces a strict 6-trading-day calendar purge (t_train <= T_val - 7, excluding
T_val - 6 through T_val - 1) so 5-day execution-lagged forward targets (t+1 -> t+6)
never overlap validation features or returns. Also provides the frozen Phase 3.5
regime splitter:
    - Development/Tuning: 2015-01-01 to 2021-12-31 (4 expanding folds: 2018-2021)
    - Quarantined Validation: 2022-01-01 to 2023-12-31
    - Held-Out Final Test: 2024-01-02 to 2024-12-20
"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def _extract_row_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    if isinstance(df.index, pd.MultiIndex) and "date" in df.index.names:
        return pd.DatetimeIndex(pd.to_datetime(df.index.get_level_values("date")))
    if "date" in df.columns:
        return pd.DatetimeIndex(pd.to_datetime(df["date"]))
    raise ValueError("df must contain 'date' as a MultiIndex level or column.")


def _resolve_trading_calendar(
    row_dates: pd.DatetimeIndex,
    calendar_dates: Optional[Sequence[pd.Timestamp]] = None,
) -> pd.DatetimeIndex:
    unique_row_dates = pd.to_datetime(row_dates.unique()).to_numpy()
    if calendar_dates is not None:
        cal = pd.to_datetime(pd.Index(calendar_dates).dropna().unique()).to_numpy()
        return pd.DatetimeIndex(np.sort(np.union1d(cal, unique_row_dates)))
    return pd.DatetimeIndex(np.sort(unique_row_dates))


class PurgedWalkForwardCV:
    """Expanding-window splitter with strict 6-trading-day calendar label purging."""

    DEFAULT_PURGE_DAYS: int = 6  # signal t -> exit t+6 => exclude T_val - 6 .. T_val - 1

    def __init__(
        self,
        n_splits: int = 5,
        purge_days: int = DEFAULT_PURGE_DAYS,
        embargo_days: int = 0,
        min_train_dates: Optional[int] = None,
        calendar_dates: Optional[Sequence[pd.Timestamp]] = None,
    ) -> None:
        """Initialize the purged walk-forward CV splitter.

        Args:
            n_splits: Number of expanding walk-forward validation folds (default: 5).
            purge_days: Trading days to purge immediately before T_val (default: 6,
                enforcing t_train <= T_val - 7).
            embargo_days: Additional trading-day buffer removed before T_val (default: 0).
            min_train_dates: Optional minimum purged training dates in the initial fold.
            calendar_dates: Optional canonical market trading calendar dates.
        """
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if purge_days < 0:
            raise ValueError("purge_days must be >= 0.")
        if embargo_days < 0:
            raise ValueError("embargo_days must be >= 0.")
        if min_train_dates is not None and min_train_dates < 1:
            raise ValueError("min_train_dates must be >= 1 when specified.")

        self.n_splits = int(n_splits)
        self.purge_days = int(purge_days)
        self.embargo_days = int(embargo_days)
        self.min_train_dates = int(min_train_dates) if min_train_dates is not None else None
        self.calendar_dates = (
            pd.DatetimeIndex(pd.to_datetime(list(calendar_dates))).sort_values().unique()
            if calendar_dates is not None
            else None
        )

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[pd.Series] = None,
        groups: Optional[pd.Series] = None,
    ) -> int:
        """Return the number of splitting iterations in the cross-validator."""
        return self.n_splits

    def split(
        self,
        df: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[pd.Series] = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate purged (train_idx, val_idx) integer position arrays for a panel.

        Enforces:
            t_train <= cal_dates[pos(T_val) - (purge_days + embargo_days + 1)]
        With default purge_days=6 and embargo_days=0, T_val - 6 through T_val - 1
        are excluded and T_val - 7 is the last eligible training date.
        """
        if df.empty:
            raise ValueError("Cannot generate splits from an empty DataFrame.")

        row_dates = _extract_row_dates(df)
        if row_dates.isna().any():
            raise ValueError("Input DataFrame contains NaT dates.")

        cal_dates = _resolve_trading_calendar(row_dates, self.calendar_dates)
        panel_dates = pd.DatetimeIndex(np.sort(row_dates.unique()))
        n_panel_dates = len(panel_dates)
        total_gap = self.purge_days + self.embargo_days

        if self.min_train_dates is not None:
            first_val_pos = self.min_train_dates + total_gap
            remaining = n_panel_dates - first_val_pos
            if remaining < self.n_splits:
                raise ValueError(
                    f"Insufficient unique dates ({n_panel_dates}) for min_train_dates={self.min_train_dates}, "
                    f"purge_gap={total_gap}, and n_splits={self.n_splits}."
                )
            val_blocks = np.array_split(np.arange(first_val_pos, n_panel_dates), self.n_splits)
            val_date_blocks = [panel_dates[block] for block in val_blocks]
        else:
            if n_panel_dates < self.n_splits + 1:
                raise ValueError(
                    f"Insufficient unique dates ({n_panel_dates}) for n_splits={self.n_splits}."
                )
            tscv = TimeSeriesSplit(n_splits=self.n_splits)
            val_date_blocks = [panel_dates[val_pos] for _, val_pos in tscv.split(panel_dates)]

        cal_lookup = {d: i for i, d in enumerate(cal_dates)}
        row_date_values = row_dates.to_numpy()

        for val_dates in val_date_blocks:
            t_val = pd.Timestamp(val_dates.min())
            val_cal_pos = cal_lookup[t_val]
            max_train_cal_pos = val_cal_pos - total_gap - 1
            if max_train_cal_pos < 0:
                raise ValueError(
                    f"Purge gap ({total_gap}) leaves zero training dates before {t_val.date()}."
                )
            max_train_date = cal_dates[max_train_cal_pos]
            train_dates = panel_dates[panel_dates <= max_train_date]
            if train_dates.empty:
                raise ValueError(
                    f"Purge gap ({total_gap}) leaves zero training dates in panel before {t_val.date()}."
                )

            train_idx = np.flatnonzero(np.isin(row_date_values, train_dates.to_numpy()))
            val_idx = np.flatnonzero(np.isin(row_date_values, val_dates.to_numpy()))
            yield train_idx, val_idx


class ResearchScheduleSplitter:
    """Frozen Phase 3.5 calendar regime splitter with strict 6-trading-day purge.

    Regimes:
        - Development/Tuning: 2015-01-01 .. 2021-12-31
          (4 expanding folds validating calendar years 2018, 2019, 2020, 2021)
        - Quarantined Validation: 2022-01-01 .. 2023-12-31
        - Held-Out Final Test: 2024-01-02 .. 2024-12-20
    """

    DEV_START: str = "2015-01-01"
    DEV_END: str = "2021-12-31"
    DEV_VAL_YEARS: tuple[int, ...] = (2018, 2019, 2020, 2021)
    VAL_START: str = "2022-01-01"
    VAL_END: str = "2023-12-31"
    TEST_START: str = "2024-01-02"
    TEST_END: str = "2024-12-20"
    DEFAULT_PURGE_DAYS: int = 6

    def __init__(
        self,
        dev_start: str = DEV_START,
        dev_end: str = DEV_END,
        dev_val_years: Sequence[int] = DEV_VAL_YEARS,
        val_start: str = VAL_START,
        val_end: str = VAL_END,
        test_start: str = TEST_START,
        test_end: str = TEST_END,
        purge_days: int = DEFAULT_PURGE_DAYS,
        calendar_dates: Optional[Sequence[pd.Timestamp]] = None,
        label_span: int = 0,
    ) -> None:
        """label_span > 0 drops evaluation signal dates whose label (and portfolio holding)
        would end after the window: a signal at t is kept only if t + label_span <= window end
        on the trading calendar. Use execution_lag + holding_period (= 6). 0 keeps every date."""
        if purge_days < 0:
            raise ValueError("purge_days must be >= 0.")
        if label_span < 0:
            raise ValueError("label_span must be >= 0.")
        self.label_span = int(label_span)
        self.dev_start = pd.Timestamp(dev_start)
        self.dev_end = pd.Timestamp(dev_end)
        self.dev_val_years = tuple(int(y) for y in dev_val_years)
        self.val_start = pd.Timestamp(val_start)
        self.val_end = pd.Timestamp(val_end)
        self.test_start = pd.Timestamp(test_start)
        self.test_end = pd.Timestamp(test_end)
        self.purge_days = int(purge_days)
        self.calendar_dates = (
            pd.DatetimeIndex(pd.to_datetime(list(calendar_dates))).sort_values().unique()
            if calendar_dates is not None
            else None
        )

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[pd.Series] = None,
        groups: Optional[pd.Series] = None,
    ) -> int:
        return len(self.dev_val_years)

    def _build_purged_split(
        self,
        df: pd.DataFrame,
        train_start: pd.Timestamp,
        val_start: pd.Timestamp,
        val_end: pd.Timestamp,
    ) -> tuple[np.ndarray, np.ndarray]:
        if df.empty:
            raise ValueError("Cannot generate regime split from an empty DataFrame.")

        row_dates = _extract_row_dates(df)
        cal_dates = _resolve_trading_calendar(row_dates, self.calendar_dates)
        panel_dates = pd.DatetimeIndex(np.sort(row_dates.unique()))

        val_dates = panel_dates[(panel_dates >= val_start) & (panel_dates <= val_end)]
        if self.label_span > 0 and not val_dates.empty:
            cal_in_window = cal_dates[cal_dates <= val_end]
            end_pos = len(cal_in_window) - 1
            pos = {d: i for i, d in enumerate(cal_dates)}
            val_dates = pd.DatetimeIndex([d for d in val_dates if pos[d] + self.label_span <= end_pos])
        if val_dates.empty:
            raise ValueError(
                f"No validation dates found in window [{val_start.date()}, {val_end.date()}]."
            )

        t_val = pd.Timestamp(val_dates.min())
        cal_lookup = {d: i for i, d in enumerate(cal_dates)}
        max_train_cal_pos = cal_lookup[t_val] - self.purge_days - 1
        if max_train_cal_pos < 0:
            raise ValueError(
                f"Purge gap ({self.purge_days}) leaves zero training dates before {t_val.date()}."
            )

        max_train_date = cal_dates[max_train_cal_pos]
        train_dates = panel_dates[
            (panel_dates >= train_start) & (panel_dates <= max_train_date)
        ]
        if train_dates.empty:
            raise ValueError(
                f"No training dates found in [{train_start.date()}, {max_train_date.date()}]."
            )

        row_date_values = row_dates.to_numpy()
        train_idx = np.flatnonzero(np.isin(row_date_values, train_dates.to_numpy()))
        val_idx = np.flatnonzero(np.isin(row_date_values, val_dates.to_numpy()))
        return train_idx, val_idx

    def iter_dev_splits(
        self, df: pd.DataFrame
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yield (val_year, train_idx, val_idx) across the 4 expanding 2018-2021 dev folds."""
        for yr in self.dev_val_years:
            yr_start = max(pd.Timestamp(f"{yr}-01-01"), self.dev_start)
            yr_end = min(pd.Timestamp(f"{yr}-12-31"), self.dev_end)
            train_idx, val_idx = self._build_purged_split(
                df,
                train_start=self.dev_start,
                val_start=yr_start,
                val_end=yr_end,
            )
            yield yr, train_idx, val_idx

    def split(
        self,
        df: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[pd.Series] = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, val_idx) for the 4 expanding development folds (2018-2021)."""
        for _, train_idx, val_idx in self.iter_dev_splits(df):
            yield train_idx, val_idx

    def get_quarantined_val_split(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (train_idx, val_idx) for frozen-model evaluation on 2022-2023."""
        return self._build_purged_split(
            df,
            train_start=self.dev_start,
            val_start=self.val_start,
            val_end=self.val_end,
        )

    def get_final_test_split(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (train_idx, test_idx) for final held-out evaluation on 2024-01-02..2024-12-20."""
        return self._build_purged_split(
            df,
            train_start=self.dev_start,
            val_start=self.test_start,
            val_end=self.test_end,
        )
