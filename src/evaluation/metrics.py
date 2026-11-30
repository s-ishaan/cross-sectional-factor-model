"""
Portfolio Performance Attribution & Risk Telemetry Engine.

Computes daily excess returns (R_t - rf_t) via ff.factors_daily.rf,
cumulative gross/net wealth trajectories, annualized risk-adjusted ratios
(Excess Sharpe, Sortino, Calmar), peak-to-trough drawdown analytics, and
multi-component transaction cost drag decomposition.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR: int = 252


def _normalize_rf_series(
    rf_series: Union[pd.Series, pd.DataFrame],
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """Align daily risk-free rate series (ff.factors_daily.rf) to target_index."""
    if isinstance(rf_series, pd.DataFrame):
        if "rf" not in rf_series.columns:
            raise ValueError("rf_series DataFrame must contain an 'rf' column.")
        if "date" in rf_series.columns:
            rf_df = rf_series[["date", "rf"]].copy()
            rf_df["date"] = pd.to_datetime(rf_df["date"]).astype("datetime64[ns]")
            rf_s = rf_df.drop_duplicates(subset=["date"], keep="last").set_index("date")["rf"]
        else:
            rf_s = rf_series["rf"].copy()
            rf_s.index = pd.to_datetime(rf_s.index).astype("datetime64[ns]")
    elif isinstance(rf_series, pd.Series):
        rf_s = rf_series.copy()
        rf_s.index = pd.to_datetime(rf_s.index).astype("datetime64[ns]")
    else:
        raise TypeError(f"Unsupported rf_series type: {type(rf_series)}")

    rf_s = pd.to_numeric(rf_s, errors="coerce").astype("float64").sort_index()
    rf_s = rf_s[~rf_s.index.duplicated(keep="last")]
    aligned = rf_s.reindex(pd.to_datetime(target_index).astype("datetime64[ns]"))
    if aligned.isna().any():
        missing_dates = aligned.index[aligned.isna()]
        raise ValueError(
            f"rf_series is missing {len(missing_dates)} date(s) required to compute excess returns "
            f"(first missing: {missing_dates[0].date()})."
        )
    aligned.name = "rf"
    return aligned


def compute_excess_returns(
    returns: pd.Series,
    rf_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    risk_free_rate: Optional[float] = None,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Compute daily excess returns R_t - rf_t using ff.factors_daily.rf.

    Falls back to a constant annualized risk_free_rate only when explicitly
    supplied (e.g., risk_free_rate=0.0 in synthetic unit tests).
    """
    clean = pd.to_numeric(returns, errors="coerce").dropna().sort_index()
    clean.index = pd.to_datetime(clean.index).astype("datetime64[ns]")
    if clean.empty:
        return pd.Series(dtype="float64", name="excess_return")

    if rf_series is not None:
        rf_daily = _normalize_rf_series(rf_series, clean.index)
    elif risk_free_rate is not None:
        rf_daily = pd.Series(
            float(risk_free_rate) / float(trading_days_per_year),
            index=clean.index,
            dtype="float64",
            name="rf",
        )
    else:
        raise ValueError(
            "Either daily rf_series (ff.factors_daily.rf) or explicit risk_free_rate "
            "must be provided to compute excess returns."
        )

    excess = (clean - rf_daily).astype("float64")
    excess.name = "excess_return"
    return excess


def compute_drawdowns(returns: pd.Series) -> dict[str, Any]:
    """Compute drawdown series, maximum drawdown, peak/trough/recovery dates, and duration."""
    clean = pd.to_numeric(returns, errors="coerce").dropna().sort_index()
    if clean.empty:
        return {
            "drawdown_series": pd.Series(dtype="float64", name="drawdown"),
            "max_drawdown": float("nan"),
            "peak_date": None,
            "trough_date": None,
            "recovery_date": None,
            "max_drawdown_duration": 0,
        }

    wealth = (1.0 + clean).cumprod()
    running_peak = np.maximum(1.0, wealth.cummax())
    drawdown = (wealth / running_peak) - 1.0
    drawdown.name = "drawdown"

    max_duration = 0
    current_duration = 0
    for is_underwater in (drawdown < -1e-15).to_numpy():
        if is_underwater:
            current_duration += 1
            if current_duration > max_duration:
                max_duration = current_duration
        else:
            current_duration = 0

    min_dd = float(drawdown.min())
    max_dd = float(-min_dd)

    if max_dd <= 1e-15:
        return {
            "drawdown_series": drawdown,
            "max_drawdown": 0.0,
            "peak_date": None,
            "trough_date": None,
            "recovery_date": None,
            "max_drawdown_duration": 0,
        }

    trough_date = drawdown.idxmin()
    peak_val = float(running_peak.loc[trough_date])
    pre_trough_wealth = wealth.loc[:trough_date]
    peak_candidates = pre_trough_wealth[
        np.isclose(pre_trough_wealth, peak_val, rtol=0.0, atol=1e-12)
    ]
    peak_date = peak_candidates.index[-1] if not peak_candidates.empty else clean.index[0]

    post_trough_wealth = wealth.loc[trough_date:]
    recovered = post_trough_wealth[post_trough_wealth >= peak_val - 1e-12]
    recovery_date = recovered.index[0] if not recovered.empty else None

    return {
        "drawdown_series": drawdown,
        "max_drawdown": max_dd,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
        "max_drawdown_duration": int(max_duration),
    }


def compute_risk_ratios(
    returns: pd.Series,
    rf_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    risk_free_rate: Optional[float] = None,
    mar: float = 0.0,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Compute annualized risk/return ratios and excess Sharpe via daily ff.factors_daily.rf.

    Requires either daily `rf_series` or an explicit `risk_free_rate` (such as `0.0`
    in synthetic tests) so risk-free discounting is never silently omitted.
    """
    clean = pd.to_numeric(returns, errors="coerce").dropna().sort_index()
    clean.index = pd.to_datetime(clean.index).astype("datetime64[ns]")
    n_days = int(len(clean))
    if n_days == 0:
        return {
            "cumulative_return": float("nan"),
            "annualized_return": float("nan"),
            "annualized_excess_return": float("nan"),
            "annualized_volatility": float("nan"),
            "annualized_excess_volatility": float("nan"),
            "sharpe_ratio": float("nan"),
            "excess_sharpe_ratio": float("nan"),
            "downside_deviation": float("nan"),
            "sortino_ratio": float("nan"),
            "max_drawdown": float("nan"),
            "calmar_ratio": float("nan"),
            "peak_date": None,
            "trough_date": None,
            "recovery_date": None,
            "max_drawdown_duration": 0,
            "hit_rate": float("nan"),
            "n_days": 0,
        }

    excess = compute_excess_returns(
        clean,
        rf_series=rf_series,
        risk_free_rate=risk_free_rate,
        trading_days_per_year=trading_days_per_year,
    )

    ann_factor = float(trading_days_per_year)
    ann_return = float(clean.mean()) * ann_factor
    ann_excess_return = float(excess.mean()) * ann_factor
    cum_return = float((1.0 + clean).prod() - 1.0)

    if n_days > 1:
        ann_vol = float(clean.std(ddof=1)) * np.sqrt(ann_factor)
        ann_excess_vol = float(excess.std(ddof=1)) * np.sqrt(ann_factor)
        excess_sharpe = (
            ann_excess_return / ann_excess_vol
            if np.isfinite(ann_excess_vol) and ann_excess_vol > 1e-15
            else float("nan")
        )
    else:
        ann_vol = float("nan")
        ann_excess_vol = float("nan")
        excess_sharpe = float("nan")

    daily_mar = mar / ann_factor
    shortfall = np.minimum(clean.to_numpy(dtype="float64") - daily_mar, 0.0)
    downside_dev = float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(ann_factor))
    sortino = (
        (ann_return - mar) / downside_dev
        if np.isfinite(downside_dev) and downside_dev > 1e-15
        else float("nan")
    )

    dd_info = compute_drawdowns(clean)
    mdd = dd_info["max_drawdown"]
    calmar = (
        ann_return / mdd
        if np.isfinite(mdd) and mdd > 1e-15
        else float("nan")
    )

    return {
        "cumulative_return": cum_return,
        "annualized_return": ann_return,
        "annualized_excess_return": ann_excess_return,
        "annualized_volatility": ann_vol,
        "annualized_excess_volatility": ann_excess_vol,
        "sharpe_ratio": excess_sharpe,
        "excess_sharpe_ratio": excess_sharpe,
        "downside_deviation": downside_dev,
        "sortino_ratio": sortino,
        "max_drawdown": mdd,
        "calmar_ratio": calmar,
        "peak_date": dd_info["peak_date"],
        "trough_date": dd_info["trough_date"],
        "recovery_date": dd_info["recovery_date"],
        "max_drawdown_duration": dd_info["max_drawdown_duration"],
        "hit_rate": float((clean > 0.0).mean()),
        "n_days": n_days,
    }


class PerformanceAttribution:
    """Computes gross/net performance attribution and cost drag decomposition."""

    def __init__(
        self,
        risk_free_rate: Optional[float] = None,
        mar: float = 0.0,
        trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
    ) -> None:
        if trading_days_per_year < 1:
            raise ValueError("trading_days_per_year must be >= 1.")
        self.risk_free_rate = float(risk_free_rate) if risk_free_rate is not None else None
        self.mar = float(mar)
        self.trading_days_per_year = int(trading_days_per_year)

    @staticmethod
    def _extract_daily_summary(
        backtest_output: Union[pd.DataFrame, dict[str, Any]]
    ) -> pd.DataFrame:
        if isinstance(backtest_output, dict):
            if "daily_summary" not in backtest_output:
                raise ValueError("Backtest output dict must contain 'daily_summary'.")
            df = backtest_output["daily_summary"].copy()
        elif isinstance(backtest_output, pd.DataFrame):
            df = backtest_output.copy()
        else:
            raise TypeError(
                f"Expected BacktestSimulator output dict or daily_summary DataFrame; got {type(backtest_output)}."
            )

        required = ("gross_return", "net_return")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"daily_summary is missing required columns: {missing}")

        return df.sort_index()

    def evaluate(
        self,
        backtest_output: Union[pd.DataFrame, dict[str, Any]],
        rf_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    ) -> dict[str, Any]:
        """Compute gross/net excess risk ratios, cumulative wealth, and cost drag."""
        df = self._extract_daily_summary(backtest_output)

        gross_ret = pd.to_numeric(df["gross_return"], errors="coerce").dropna()
        net_ret = pd.to_numeric(df["net_return"], errors="coerce").dropna()

        active_idx = gross_ret.index.intersection(net_ret.index)
        active_df = df.loc[active_idx]

        gross_metrics = compute_risk_ratios(
            gross_ret,
            rf_series=rf_series,
            risk_free_rate=self.risk_free_rate,
            mar=self.mar,
            trading_days_per_year=self.trading_days_per_year,
        )
        net_metrics = compute_risk_ratios(
            net_ret,
            rf_series=rf_series,
            risk_free_rate=self.risk_free_rate,
            mar=self.mar,
            trading_days_per_year=self.trading_days_per_year,
        )

        gross_excess = compute_excess_returns(
            gross_ret,
            rf_series=rf_series,
            risk_free_rate=self.risk_free_rate,
            trading_days_per_year=self.trading_days_per_year,
        )
        net_excess = compute_excess_returns(
            net_ret,
            rf_series=rf_series,
            risk_free_rate=self.risk_free_rate,
            trading_days_per_year=self.trading_days_per_year,
        )

        cum_gross = (1.0 + gross_ret).cumprod()
        cum_gross.name = "cum_gross_index"
        cum_net = (1.0 + net_ret).cumprod()
        cum_net.name = "cum_net_index"

        gross_dd = compute_drawdowns(gross_ret)
        net_dd = compute_drawdowns(net_ret)

        ann_factor = float(self.trading_days_per_year)
        if not active_df.empty:
            turnover_s = (
                pd.to_numeric(active_df["turnover"], errors="coerce").fillna(0.0)
                if "turnover" in active_df.columns
                else pd.Series(0.0, index=active_df.index)
            )
            fee_s = (
                pd.to_numeric(active_df["fee_cost"], errors="coerce").fillna(0.0)
                if "fee_cost" in active_df.columns
                else pd.Series(0.0, index=active_df.index)
            )
            impact_s = (
                pd.to_numeric(active_df["impact_cost"], errors="coerce").fillna(0.0)
                if "impact_cost" in active_df.columns
                else pd.Series(0.0, index=active_df.index)
            )
            borrow_s = (
                pd.to_numeric(active_df["borrow_cost"], errors="coerce").fillna(0.0)
                if "borrow_cost" in active_df.columns
                else pd.Series(0.0, index=active_df.index)
            )
            total_cost_s = (
                pd.to_numeric(active_df["total_cost"], errors="coerce").fillna(0.0)
                if "total_cost" in active_df.columns
                else (fee_s + impact_s + borrow_s)
            )

            mean_daily_turnover = float(turnover_s.mean())
            ann_turnover = mean_daily_turnover * ann_factor
            mean_fee = float(fee_s.mean())
            mean_impact = float(impact_s.mean())
            mean_borrow = float(borrow_s.mean())
            mean_total = float(total_cost_s.mean())
            total_cost_sum = float(total_cost_s.sum())
        else:
            mean_daily_turnover = float("nan")
            ann_turnover = float("nan")
            mean_fee = float("nan")
            mean_impact = float("nan")
            mean_borrow = float("nan")
            mean_total = float("nan")
            total_cost_sum = float("nan")

        bps_scale = ann_factor * 10_000.0
        cost_decomposition = {
            "mean_daily_turnover": mean_daily_turnover,
            "annualized_turnover": ann_turnover,
            "total_cost_drag": total_cost_sum,
            "mean_daily_fee_bps": mean_fee * 10_000.0,
            "mean_daily_impact_bps": mean_impact * 10_000.0,
            "mean_daily_borrow_bps": mean_borrow * 10_000.0,
            "mean_daily_total_cost_bps": mean_total * 10_000.0,
            "annualized_fee_drag_bps": mean_fee * bps_scale,
            "annualized_impact_drag_bps": mean_impact * bps_scale,
            "annualized_borrow_drag_bps": mean_borrow * bps_scale,
            "annualized_total_cost_drag_bps": mean_total * bps_scale,
            "gross_minus_net_annualized_return": (
                gross_metrics["annualized_return"] - net_metrics["annualized_return"]
                if np.isfinite(gross_metrics["annualized_return"])
                and np.isfinite(net_metrics["annualized_return"])
                else float("nan")
            ),
            "fee_share": (
                mean_fee / mean_total if np.isfinite(mean_total) and mean_total > 0.0 else 0.0
            ),
            "impact_share": (
                mean_impact / mean_total if np.isfinite(mean_total) and mean_total > 0.0 else 0.0
            ),
            "borrow_share": (
                mean_borrow / mean_total if np.isfinite(mean_total) and mean_total > 0.0 else 0.0
            ),
        }

        summary_table = pd.DataFrame(
            {
                "Gross": {
                    "Cumulative Return": gross_metrics["cumulative_return"],
                    "Annualized Return": gross_metrics["annualized_return"],
                    "Annualized Excess Return": gross_metrics["annualized_excess_return"],
                    "Annualized Volatility": gross_metrics["annualized_volatility"],
                    "Excess Sharpe Ratio": gross_metrics["excess_sharpe_ratio"],
                    "Downside Deviation": gross_metrics["downside_deviation"],
                    "Sortino Ratio": gross_metrics["sortino_ratio"],
                    "Max Drawdown": gross_metrics["max_drawdown"],
                    "Calmar Ratio": gross_metrics["calmar_ratio"],
                    "Max Drawdown Duration": gross_metrics["max_drawdown_duration"],
                    "Hit Rate": gross_metrics["hit_rate"],
                },
                "Net": {
                    "Cumulative Return": net_metrics["cumulative_return"],
                    "Annualized Return": net_metrics["annualized_return"],
                    "Annualized Excess Return": net_metrics["annualized_excess_return"],
                    "Annualized Volatility": net_metrics["annualized_volatility"],
                    "Excess Sharpe Ratio": net_metrics["excess_sharpe_ratio"],
                    "Downside Deviation": net_metrics["downside_deviation"],
                    "Sortino Ratio": net_metrics["sortino_ratio"],
                    "Max Drawdown": net_metrics["max_drawdown"],
                    "Calmar Ratio": net_metrics["calmar_ratio"],
                    "Max Drawdown Duration": net_metrics["max_drawdown_duration"],
                    "Hit Rate": net_metrics["hit_rate"],
                },
            }
        )

        return {
            "gross": gross_metrics,
            "net": net_metrics,
            "gross_excess_returns": gross_excess,
            "net_excess_returns": net_excess,
            "cumulative_gross_index": cum_gross,
            "cumulative_net_index": cum_net,
            "gross_drawdowns": gross_dd,
            "net_drawdowns": net_dd,
            "cost_decomposition": cost_decomposition,
            "summary_table": summary_table,
        }
