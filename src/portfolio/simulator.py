"""
5-Overlapping-Cohort Execution Simulator & Transaction Cost Engine.

Implements the Phase 3.5 portfolio simulation engine:
    - 5 Overlapping Cohorts (20% of capital enters each day at t+1 close,
      drifts unrebalanced across t+2..t+6, and exits at t+6 close).
    - Mid-horizon delistings (t+2..t+6): realize delisting-adjusted R_total on
      dlstdt and hold proceeds in 0% cash until cohort maturity (no early
      rebalancing).
    - Linear transaction cost: Cost_t = 2c * Turnover_t (c = 5 bps baseline;
      10 & 15 bps sensitivity) where Turnover_t = 0.5 * sum(|delta_w|).
    - Short borrow drag: sum_{w < 0} (b / 252) * |w| (= 0.5 * (b / 252) for
      Option B steady state; 0 for Long-Only).
    - Square-root market impact & ADV participation guards strictly gated
      behind use_market_impact=False (disabled by default).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import pandas as pd


class TransactionCostModel:
    """Linear fee, short borrow drag, and optional square-root market impact model."""

    DEFAULT_FEE_RATE: float = 5e-4          # c = 5 bps linear fee (Cost = 2c * Turnover)
    DEFAULT_BORROW_RATE: float = 0.0050     # b = 50 bps annualized borrow rate
    DEFAULT_IMPACT_COEFF: float = 0.10      # Optional square-root impact eta (gated)
    DEFAULT_AUM: float = 100_000_000.0      # Optional AUM for gated impact/ADV checks
    DEFAULT_MAX_PARTICIPATION: float = 0.015  # Optional 1.5% ADV guard (gated)
    TRADING_DAYS_PER_YEAR: int = 252

    def __init__(
        self,
        fee_rate: float = DEFAULT_FEE_RATE,
        borrow_rate: float = DEFAULT_BORROW_RATE,
        use_market_impact: bool = False,
        impact_coeff: float = DEFAULT_IMPACT_COEFF,
        aum: float = DEFAULT_AUM,
        max_participation: float = DEFAULT_MAX_PARTICIPATION,
        trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
    ) -> None:
        if fee_rate < 0.0:
            raise ValueError("fee_rate must be non-negative.")
        if borrow_rate < 0.0:
            raise ValueError("borrow_rate must be non-negative.")
        if impact_coeff < 0.0:
            raise ValueError("impact_coeff must be non-negative.")
        if aum <= 0.0:
            raise ValueError("aum must be strictly positive.")
        if max_participation <= 0.0:
            raise ValueError("max_participation must be strictly positive.")
        if trading_days_per_year < 1:
            raise ValueError("trading_days_per_year must be >= 1.")

        self.fee_rate = float(fee_rate)
        self.borrow_rate = float(borrow_rate)
        self.use_market_impact = bool(use_market_impact)
        self.impact_coeff = float(impact_coeff)
        self.aum = float(aum)
        self.max_participation = float(max_participation)
        self.trading_days_per_year = int(trading_days_per_year)

    def compute_linear_fee(self, delta_weights: np.ndarray | pd.Series) -> float:
        """Compute Cost_fee = 2 * c * Turnover_t = c * sum(|delta_w|)."""
        dw = np.asarray(delta_weights, dtype="float64")
        turnover = 0.5 * float(np.nansum(np.abs(dw)))
        return 2.0 * self.fee_rate * turnover

    def compute_market_impact(
        self,
        delta_weights: np.ndarray | pd.Series,
        daily_volatility: Optional[np.ndarray | pd.Series],
        adv: Optional[np.ndarray | pd.Series],
    ) -> float:
        """Square-root impact, sum_i |dw_i| * eta * sigma_i * sqrt(|dw_i| * AUM / ADV_i), as a fraction of NAV; 0.0 if disabled."""
        if (
            not self.use_market_impact
            or self.impact_coeff == 0.0
            or daily_volatility is None
            or adv is None
        ):
            return 0.0

        abs_dw = np.abs(np.asarray(delta_weights, dtype="float64"))
        sigma = np.asarray(daily_volatility, dtype="float64")
        adv_arr = np.asarray(adv, dtype="float64")

        valid = (
            (abs_dw > 0.0)
            & np.isfinite(sigma)
            & (sigma > 0.0)
            & np.isfinite(adv_arr)
            & (adv_arr > 0.0)
        )
        if not np.any(valid):
            return 0.0

        participation = (abs_dw[valid] * self.aum) / adv_arr[valid]
        # Square-root impact: the price moves by eta * sigma * sqrt(Q / ADV) against the trade,
        # paid on the traded notional |dw| * AUM, so the cost as a fraction of NAV is |dw| times that.
        impact_terms = abs_dw[valid] * self.impact_coeff * sigma[valid] * np.sqrt(participation)
        return float(np.sum(impact_terms))

    def compute_borrow_cost(
        self,
        target_weights: np.ndarray | pd.Series,
        borrow_rates: Optional[np.ndarray | pd.Series] = None,
    ) -> float:
        """Compute daily short borrow drag = sum_{w < 0} (b / 252) * |w|."""
        w = np.asarray(target_weights, dtype="float64")
        short_mask = np.isfinite(w) & (w < 0.0)
        if not np.any(short_mask):
            return 0.0

        if borrow_rates is None:
            rates = np.full_like(w, self.borrow_rate, dtype="float64")
        else:
            rates = np.asarray(borrow_rates, dtype="float64")
            rates = np.where(np.isfinite(rates) & (rates >= 0.0), rates, self.borrow_rate)

        daily_rates = rates[short_mask] / float(self.trading_days_per_year)
        return float(np.sum(daily_rates * np.abs(w[short_mask])))

    def find_liquidity_violations(
        self,
        delta_weights: np.ndarray | pd.Series,
        adv: Optional[np.ndarray | pd.Series],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Identify trades exceeding |delta_w| * AUM <= rho_max * ADV (only when enabled)."""
        abs_dw = np.abs(np.asarray(delta_weights, dtype="float64"))
        trade_notional = abs_dw * self.aum
        if not self.use_market_impact or adv is None:
            empty_mask = np.zeros(abs_dw.shape, dtype=bool)
            return empty_mask, trade_notional, np.full_like(trade_notional, np.inf)

        adv_arr = np.asarray(adv, dtype="float64")
        max_allowed = np.where(
            np.isfinite(adv_arr) & (adv_arr > 0.0),
            self.max_participation * adv_arr,
            0.0,
        )
        violation_mask = (trade_notional > 0.0) & (trade_notional > max_allowed + 1e-12)
        return violation_mask, trade_notional, max_allowed

    def cap_trades_to_liquidity(
        self,
        delta_weights: np.ndarray | pd.Series,
        adv: Optional[np.ndarray | pd.Series],
    ) -> np.ndarray:
        """Clamp |delta_w| so |delta_w| * AUM <= rho_max * ADV while preserving direction."""
        dw = np.asarray(delta_weights, dtype="float64")
        if not self.use_market_impact or adv is None:
            return dw.copy()

        adv_arr = np.asarray(adv, dtype="float64")
        max_abs_dw = np.where(
            np.isfinite(adv_arr) & (adv_arr > 0.0),
            (self.max_participation * adv_arr) / self.aum,
            0.0,
        )
        return np.clip(dw, -max_abs_dw, max_abs_dw)

    def compute_costs(
        self,
        target_weights: np.ndarray | pd.Series,
        delta_weights: np.ndarray | pd.Series,
        daily_volatility: Optional[np.ndarray | pd.Series] = None,
        adv: Optional[np.ndarray | pd.Series] = None,
        borrow_rates: Optional[np.ndarray | pd.Series] = None,
    ) -> dict[str, float]:
        """Compute transaction cost breakdown for one step."""
        fee_cost = self.compute_linear_fee(delta_weights)
        impact_cost = self.compute_market_impact(delta_weights, daily_volatility, adv)
        borrow_cost = self.compute_borrow_cost(target_weights, borrow_rates)
        return {
            "fee_cost": fee_cost,
            "impact_cost": impact_cost,
            "borrow_cost": borrow_cost,
            "total_cost": fee_cost + impact_cost + borrow_cost,
        }


@dataclass
class _CohortState:
    """Internal state of one unrebalanced overlapping cohort."""

    age: int
    weights: np.ndarray


class BacktestSimulator:
    """Simulates 5-overlapping-cohort drift, delisting cash settlement, and friction."""

    VALID_LIQUIDITY_MODES: tuple[str, ...] = ("warn", "flag", "cap", "clamp", "ignore")

    def __init__(
        self,
        cost_model: Optional[TransactionCostModel] = None,
        n_cohorts: int = 5,
        use_market_impact: bool = False,
        liquidity_mode: str = "ignore",
        vol_window: int = 21,
        trading_days_per_year: int = 252,
    ) -> None:
        """Initialize the backtest simulator.

        Args:
            cost_model: TransactionCostModel instance. Defaults to baseline 5 bps linear
                fee, 50 bps borrow rate, and use_market_impact=False.
            n_cohorts: Number of overlapping cohorts (default: 5, 20% capital per cohort).
            use_market_impact: Whether to enable optional Almgren-Chriss market impact
                and ADV participation guards (default: False).
            liquidity_mode: Guard behavior when use_market_impact=True ('ignore',
                'warn', 'cap'). Ignored when use_market_impact=False.
            vol_window: Lookback window for realized volatility if impact is enabled.
            trading_days_per_year: Annualization factor (default: 252).
        """
        if n_cohorts < 1:
            raise ValueError("n_cohorts must be >= 1.")
        if liquidity_mode not in self.VALID_LIQUIDITY_MODES:
            raise ValueError(
                f"liquidity_mode must be one of {self.VALID_LIQUIDITY_MODES}; got '{liquidity_mode}'."
            )
        if vol_window < 2:
            raise ValueError("vol_window must be >= 2.")

        eff_impact = bool(
            use_market_impact or (cost_model is not None and cost_model.use_market_impact)
        )
        if cost_model is None:
            self.cost_model = TransactionCostModel(
                use_market_impact=eff_impact,
                trading_days_per_year=trading_days_per_year,
            )
        else:
            self.cost_model = cost_model
            self.cost_model.use_market_impact = eff_impact

        self.n_cohorts = int(n_cohorts)
        self.use_market_impact = eff_impact
        self.liquidity_mode = liquidity_mode
        self.vol_window = int(vol_window)
        self.trading_days_per_year = int(trading_days_per_year)

    @staticmethod
    def _to_wide_matrix(
        data: Union[pd.DataFrame, pd.Series],
        value_col: Optional[str] = None,
        candidate_cols: tuple[str, ...] = (),
        fill_value: Optional[float] = None,
        name: str = "data",
    ) -> pd.DataFrame:
        """Convert either a wide (date x permno) DataFrame or MultiIndex panel to wide float64."""
        if isinstance(data, pd.Series):
            if not isinstance(data.index, pd.MultiIndex) or not {"date", "permno"}.issubset(
                set(data.index.names)
            ):
                raise ValueError(
                    f"Series input for {name} must have MultiIndex ['date', 'permno']."
                )
            df = data.to_frame(name="_val").reset_index()
            col = "_val"
        elif isinstance(data, pd.DataFrame):
            has_multi = isinstance(data.index, pd.MultiIndex) and {"date", "permno"}.issubset(
                set(data.index.names)
            )
            has_cols = {"date", "permno"}.issubset(set(data.columns))
            if has_multi or has_cols:
                df = data.reset_index() if has_multi else data.copy()
                if value_col is not None:
                    if value_col not in df.columns:
                        raise ValueError(f"Column '{value_col}' not found in {name}.")
                    col = value_col
                else:
                    found = next((c for c in candidate_cols if c in df.columns), None)
                    if found is None:
                        non_key_cols = [c for c in df.columns if c not in ("date", "permno")]
                        if len(non_key_cols) == 1:
                            found = non_key_cols[0]
                        else:
                            raise ValueError(
                                f"Cannot infer value column for {name}; specify column explicitly."
                            )
                    col = found
            else:
                wide = data.copy()
                wide.index = pd.to_datetime(wide.index).astype("datetime64[ns]")
                wide.index.name = "date"
                wide.columns = pd.Index([int(c) for c in wide.columns], name="permno")
                wide = wide.apply(pd.to_numeric, errors="coerce").astype("float64")
                wide = wide.sort_index().sort_index(axis=1)
                if fill_value is not None:
                    wide = wide.fillna(fill_value)
                return wide
        else:
            raise TypeError(f"Unsupported type for {name}: {type(data)}")

        if df.empty:
            return pd.DataFrame(dtype="float64")

        df = df.dropna(subset=["date", "permno"]).copy()
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        df["permno"] = pd.to_numeric(df["permno"], errors="coerce")
        df = df.dropna(subset=["permno"]).copy()
        df["permno"] = df["permno"].astype("int64")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        if df.duplicated(subset=["date", "permno"]).any():
            df = df.drop_duplicates(subset=["date", "permno"], keep="last")

        wide = df.pivot(index="date", columns="permno", values=col).sort_index().sort_index(axis=1)
        wide.index.name = "date"
        wide.columns.name = "permno"
        if fill_value is not None:
            wide = wide.fillna(fill_value)
        return wide

    def _resolve_optional_matrix(
        self,
        data: Optional[Union[pd.DataFrame, pd.Series, float]],
        dates: pd.DatetimeIndex,
        permnos: pd.Index,
        value_col: Optional[str],
        candidate_cols: tuple[str, ...],
        name: str,
    ) -> Optional[pd.DataFrame]:
        if data is None:
            return None
        if np.isscalar(data):
            return pd.DataFrame(float(data), index=dates, columns=permnos, dtype="float64")
        wide = self._to_wide_matrix(
            data, value_col=value_col, candidate_cols=candidate_cols, name=name
        )
        return wide.reindex(index=dates, columns=permnos)

    @staticmethod
    def _extract_delisting_matrix(
        returns: Union[pd.DataFrame, pd.Series],
        is_delisting_day: Optional[Union[pd.DataFrame, pd.Series]],
        returns_aligned: pd.DataFrame,
        all_permnos: pd.Index,
    ) -> np.ndarray:
        """Build boolean (n_ret_dates x n_assets) mask of terminal delisting settlement days."""
        n_ret, n_assets = returns_aligned.shape
        ret_dates = returns_aligned.index

        explicit_src = is_delisting_day
        if explicit_src is None and isinstance(returns, pd.DataFrame):
            if "is_delisting_day" in returns.columns:
                explicit_src = returns

        if explicit_src is not None:
            delist_wide = BacktestSimulator._to_wide_matrix(
                explicit_src,
                value_col="is_delisting_day" if isinstance(explicit_src, pd.DataFrame) else None,
                candidate_cols=("is_delisting_day",),
                fill_value=0.0,
                name="is_delisting_day",
            )
            delist_aligned = (
                delist_wide.reindex(index=ret_dates, columns=all_permnos)
                .fillna(0.0)
                .to_numpy(dtype="float64")
                != 0.0
            )
            return delist_aligned

        # Fallback: if an asset's last valid return occurs strictly before the end of
        # returns_aligned, treat that final active day as its delisting settlement day.
        ret_notna = returns_aligned.notna().to_numpy(dtype=bool)
        delist_mask = np.zeros((n_ret, n_assets), dtype=bool)
        for col_idx in range(n_assets):
            valid_rows = np.flatnonzero(ret_notna[:, col_idx])
            if len(valid_rows) > 0:
                last_pos = int(valid_rows[-1])
                if last_pos < n_ret - 1:
                    delist_mask[last_pos, col_idx] = True
        return delist_mask

    @staticmethod
    def _shift_weights_for_lag(
        weights_wide: pd.DataFrame,
        returns_dates: pd.DatetimeIndex,
        execution_lag: int,
    ) -> pd.DataFrame:
        if execution_lag == 0 or weights_wide.empty:
            return weights_wide
        if len(returns_dates) <= execution_lag:
            return weights_wide.iloc[0:0].copy()

        date_map = {
            pd.Timestamp(returns_dates[i]): pd.Timestamp(returns_dates[i + execution_lag])
            for i in range(len(returns_dates) - execution_lag)
        }
        shifted = weights_wide.copy()
        shifted.index = shifted.index.map(date_map)
        shifted = shifted.loc[shifted.index.notna()].copy()
        shifted.index = pd.DatetimeIndex(shifted.index, name="date")
        return shifted.sort_index()

    def run(
        self,
        weights: Union[pd.DataFrame, pd.Series],
        returns: Union[pd.DataFrame, pd.Series],
        daily_volatility: Optional[Union[pd.DataFrame, pd.Series]] = None,
        adv: Optional[Union[pd.DataFrame, pd.Series]] = None,
        borrow_rates: Optional[Union[pd.DataFrame, pd.Series, float]] = None,
        is_delisting_day: Optional[Union[pd.DataFrame, pd.Series]] = None,
        execution_lag: int = 0,
        weight_col: Optional[str] = None,
        return_col: Optional[str] = None,
        volatility_col: Optional[str] = None,
        adv_col: Optional[str] = None,
        volatility_is_annualized: bool = False,
    ) -> dict[str, Any]:
        """Execute multi-cohort simulation with passive drift, delisting cash settlement, and costs.

        Args:
            weights: Target unit-NAV weights (wide date x permno or MultiIndex panel).
            returns: Daily total returns R_{i,t} (wide or MultiIndex panel with ret_adj/ret).
            daily_volatility: Optional daily volatility (only used if use_market_impact=True).
            adv: Optional ADV in USD (only used if use_market_impact=True).
            borrow_rates: Optional annualized borrow rates (defaults to cost_model.borrow_rate).
            is_delisting_day: Optional boolean panel/wide matrix flagging terminal delistings.
            execution_lag: Trading-day shift applied to weights before cohort entry
                (default: 0 when weights are already aligned to t+1 entry close; set 1 if
                passing raw signal-date t weights).
            weight_col: Optional weight column name.
            return_col: Optional return column name.
            volatility_col: Optional volatility column name.
            adv_col: Optional ADV column name.
            volatility_is_annualized: Set True if passing annualized volatility.
        """
        if execution_lag < 0:
            raise ValueError("execution_lag must be >= 0.")

        weights_wide = self._to_wide_matrix(
            weights,
            value_col=weight_col,
            candidate_cols=("weight",),
            fill_value=0.0,
            name="weights",
        )
        returns_wide = self._to_wide_matrix(
            returns,
            value_col=return_col,
            candidate_cols=("ret_adj", "ret", "return"),
            fill_value=None,
            name="returns",
        )

        if weights_wide.empty or returns_wide.empty:
            empty_summary = pd.DataFrame(
                columns=[
                    "gross_return",
                    "net_return",
                    "fee_cost",
                    "impact_cost",
                    "borrow_cost",
                    "total_cost",
                    "turnover",
                    "traded_notional",
                    "gross_exposure",
                    "net_exposure",
                    "long_exposure",
                    "short_exposure",
                    "cash_exposure",
                    "n_active_cohorts",
                    "n_liquidity_violations",
                    "max_participation_ratio",
                ]
            )
            empty_summary.index = pd.DatetimeIndex([], name="date")
            return {
                "daily_summary": empty_summary,
                "executed_weights": pd.DataFrame(dtype="float64"),
                "drifted_weights": pd.DataFrame(dtype="float64"),
                "trades": pd.DataFrame(dtype="float64"),
                "liquidity_violations": pd.DataFrame(
                    columns=[
                        "date",
                        "permno",
                        "abs_delta_weight",
                        "trade_notional",
                        "adv",
                        "participation_ratio",
                        "max_allowed_notional",
                    ]
                ),
            }

        if execution_lag > 0:
            weights_wide = self._shift_weights_for_lag(
                weights_wide, returns_wide.index, execution_lag=execution_lag
            )
            if weights_wide.empty:
                raise ValueError(
                    f"execution_lag={execution_lag} shifted all weight dates past available returns."
                )

        all_permnos = weights_wide.columns.union(returns_wide.columns).sort_values()
        returns_aligned = returns_wide.reindex(columns=all_permnos)
        ret_dates = returns_aligned.index

        start_date = weights_wide.index.min()
        last_entry_date = weights_wide.index.max()
        start_pos_arr = np.flatnonzero(ret_dates >= start_date)
        last_entry_arr = np.flatnonzero(ret_dates <= last_entry_date)
        if len(start_pos_arr) == 0 or len(last_entry_arr) == 0:
            raise ValueError(
                "No overlapping dates between weights and returns."
            )
        start_pos = int(start_pos_arr[0])
        last_entry_pos = int(last_entry_arr[-1])
        # For overlapping cohorts (n_cohorts > 1), extend simulation to allow the final
        # entering cohort to drift and mature at t + n_cohorts close.
        end_pos = (
            min(len(ret_dates) - 1, last_entry_pos + self.n_cohorts)
            if self.n_cohorts > 1
            else last_entry_pos
        )
        sim_dates = ret_dates[start_pos : end_pos + 1]

        weights_aligned = weights_wide.reindex(index=sim_dates, columns=all_permnos)
        entry_mask = sim_dates.isin(weights_wide.index)

        delist_matrix = self._extract_delisting_matrix(
            returns=returns,
            is_delisting_day=is_delisting_day,
            returns_aligned=returns_aligned,
            all_permnos=all_permnos,
        )

        # Resolve optional impact/ADV inputs only when market impact is enabled
        if self.use_market_impact:
            adv_aligned = self._resolve_optional_matrix(
                adv, sim_dates, all_permnos, value_col=adv_col, candidate_cols=("adv_21d", "adv"), name="adv"
            )
            if daily_volatility is not None:
                vol_aligned = self._resolve_optional_matrix(
                    daily_volatility,
                    sim_dates,
                    all_permnos,
                    value_col=volatility_col,
                    candidate_cols=("daily_vol", "vol_21d", "volatility"),
                    name="daily_volatility",
                )
                if volatility_is_annualized and vol_aligned is not None:
                    vol_aligned = vol_aligned / np.sqrt(float(self.trading_days_per_year))
            elif adv_aligned is not None:
                rolling_vol = returns_aligned.rolling(
                    window=self.vol_window, min_periods=min(2, self.vol_window)
                ).std(ddof=1)
                vol_aligned = rolling_vol.reindex(index=sim_dates, columns=all_permnos)
            else:
                vol_aligned = None
        else:
            adv_aligned = None
            vol_aligned = None

        borrow_aligned = self._resolve_optional_matrix(
            borrow_rates,
            sim_dates,
            all_permnos,
            value_col=None,
            candidate_cols=("borrow_rate", "rate"),
            name="borrow_rates",
        )

        ret_pos_lookup = {d: i for i, d in enumerate(ret_dates)}
        ret_values = returns_aligned.to_numpy(dtype="float64")
        n_sim = len(sim_dates)
        n_assets = len(all_permnos)
        cohort_capital = 1.0 / float(self.n_cohorts)

        exec_arr = np.zeros((n_sim, n_assets), dtype="float64")
        drift_arr = np.zeros((n_sim, n_assets), dtype="float64")
        trade_arr = np.zeros((n_sim, n_assets), dtype="float64")

        summary_rows: list[dict[str, Any]] = []
        violation_records: list[dict[str, Any]] = []

        active_cohorts: list[_CohortState] = []
        prev_gross_ret = 0.0

        for step, date in enumerate(sim_dates):
            pos = ret_pos_lookup[date]

            # 1. Advance existing cohorts through day's returns & settle delistings to 0% cash
            if step > 0 and active_cohorts:
                r_curr = np.nan_to_num(ret_values[pos], nan=0.0)
                denom = 1.0 + prev_gross_ret
                if not np.isfinite(denom) or denom <= 1e-12:
                    denom = 1e-12
                scale = (1.0 + r_curr) / denom
                delisted_today = delist_matrix[pos]
                for cohort in active_cohorts:
                    cohort.age += 1
                    cohort.weights = cohort.weights * scale
                    if np.any(delisted_today):
                        cohort.weights[delisted_today] = 0.0

            # Pre-trade drifted weights across all active cohorts (after delisting cash settlement)
            if active_cohorts:
                drifted_w = np.sum([c.weights for c in active_cohorts], axis=0)
            else:
                drifted_w = np.zeros(n_assets, dtype="float64")

            # 2. Mature & exit cohorts that reached n_cohorts holding intervals (t+6 close)
            continuing_cohorts: list[_CohortState] = []
            for cohort in active_cohorts:
                if cohort.age < self.n_cohorts:
                    continuing_cohorts.append(cohort)
            active_cohorts = continuing_cohorts

            # 3. Enter new cohort (20% of capital at t+1 close)
            if entry_mask[step]:
                w_target = np.nan_to_num(
                    weights_aligned.iloc[step].to_numpy(dtype="float64"), nan=0.0
                )
                if np.any(w_target != 0.0):
                    active_cohorts.append(
                        _CohortState(age=0, weights=cohort_capital * w_target)
                    )

            if active_cohorts:
                executed_w = np.sum([c.weights for c in active_cohorts], axis=0)
            else:
                executed_w = np.zeros(n_assets, dtype="float64")

            delta_w = executed_w - drifted_w

            # 4. Optional market impact & ADV participation guards (disabled by default)
            adv_row = (
                adv_aligned.iloc[step].to_numpy(dtype="float64")
                if adv_aligned is not None
                else None
            )
            vol_row = (
                vol_aligned.iloc[step].to_numpy(dtype="float64")
                if vol_aligned is not None
                else None
            )
            borrow_row = (
                borrow_aligned.iloc[step].to_numpy(dtype="float64")
                if borrow_aligned is not None
                else None
            )

            n_violations = 0
            max_part = 0.0
            if self.use_market_impact:
                viol_mask, trade_notional, max_allowed = self.cost_model.find_liquidity_violations(
                    delta_w, adv_row
                )
                n_violations = int(np.sum(viol_mask))
                if adv_row is not None:
                    pos_adv = np.isfinite(adv_row) & (adv_row > 0.0) & (trade_notional > 0.0)
                    if np.any(pos_adv):
                        max_part = float(np.max(trade_notional[pos_adv] / adv_row[pos_adv]))
                    elif n_violations > 0:
                        max_part = float("inf")

                if n_violations > 0:
                    for idx in np.flatnonzero(viol_mask):
                        adv_val = float(adv_row[idx]) if adv_row is not None else float("nan")
                        part_ratio = (
                            float(trade_notional[idx] / adv_val)
                            if np.isfinite(adv_val) and adv_val > 0.0
                            else float("inf")
                        )
                        violation_records.append(
                            {
                                "date": date,
                                "permno": int(all_permnos[idx]),
                                "abs_delta_weight": float(abs(delta_w[idx])),
                                "trade_notional": float(trade_notional[idx]),
                                "adv": adv_val,
                                "participation_ratio": part_ratio,
                                "max_allowed_notional": float(max_allowed[idx]),
                            }
                        )

                    if self.liquidity_mode in ("cap", "clamp"):
                        delta_w = self.cost_model.cap_trades_to_liquidity(delta_w, adv_row)
                        executed_w = drifted_w + delta_w

            # 5. Costs: linear 2c * Turnover_t + borrow drag + optional impact
            costs = self.cost_model.compute_costs(
                target_weights=executed_w,
                delta_weights=delta_w,
                daily_volatility=vol_row,
                adv=adv_row,
                borrow_rates=borrow_row,
            )

            traded_notional_frac = float(np.sum(np.abs(delta_w)))
            turnover = 0.5 * traded_notional_frac

            if not np.any(executed_w != 0.0):
                # All cohorts matured/exited into cash at close (e.g., terminal exit day)
                gross_ret = 0.0
                net_ret = -costs["total_cost"]
            elif pos + 1 < len(ret_dates):
                r_next = np.nan_to_num(ret_values[pos + 1], nan=0.0)
                gross_ret = float(np.dot(executed_w, r_next))
                net_ret = gross_ret - costs["total_cost"]
            else:
                gross_ret = float("nan")
                net_ret = float("nan")

            drift_arr[step] = drifted_w
            exec_arr[step] = executed_w
            trade_arr[step] = delta_w

            long_exp = float(np.sum(executed_w[executed_w > 0.0]))
            short_exp = float(np.sum(executed_w[executed_w < 0.0]))
            gross_exp = long_exp - short_exp
            cash_exp = max(0.0, 1.0 - gross_exp)

            summary_rows.append(
                {
                    "date": date,
                    "gross_return": gross_ret,
                    "net_return": net_ret,
                    "fee_cost": costs["fee_cost"],
                    "impact_cost": costs["impact_cost"],
                    "borrow_cost": costs["borrow_cost"],
                    "total_cost": costs["total_cost"],
                    "turnover": turnover,
                    "traded_notional": traded_notional_frac,
                    "gross_exposure": gross_exp,
                    "net_exposure": long_exp + short_exp,
                    "long_exposure": long_exp,
                    "short_exposure": short_exp,
                    "cash_exposure": cash_exp,
                    "n_active_cohorts": len(active_cohorts),
                    "n_liquidity_violations": n_violations,
                    "max_participation_ratio": max_part,
                }
            )

            prev_gross_ret = gross_ret if np.isfinite(gross_ret) else 0.0

        if (
            self.use_market_impact
            and violation_records
            and self.liquidity_mode in ("warn", "flag", "cap", "clamp")
        ):
            action_msg = (
                "Capped to ADV limit."
                if self.liquidity_mode in ("cap", "clamp")
                else "Flagged without clamping."
            )
            warnings.warn(
                f"{len(violation_records)} trade(s) exceeded max ADV participation "
                f"({self.cost_model.max_participation:.2%}). {action_msg}",
                UserWarning,
                stacklevel=2,
            )

        daily_summary = pd.DataFrame(summary_rows).set_index("date")
        daily_summary.index = pd.DatetimeIndex(daily_summary.index, name="date")

        executed_df = pd.DataFrame(exec_arr, index=sim_dates, columns=all_permnos)
        drifted_df = pd.DataFrame(drift_arr, index=sim_dates, columns=all_permnos)
        trades_df = pd.DataFrame(trade_arr, index=sim_dates, columns=all_permnos)

        violations_df = (
            pd.DataFrame(violation_records)
            if violation_records
            else pd.DataFrame(
                columns=[
                    "date",
                    "permno",
                    "abs_delta_weight",
                    "trade_notional",
                    "adv",
                    "participation_ratio",
                    "max_allowed_notional",
                ]
            )
        )

        return {
            "daily_summary": daily_summary,
            "executed_weights": executed_df,
            "drifted_weights": drifted_df,
            "trades": trades_df,
            "liquidity_violations": violations_df,
        }
