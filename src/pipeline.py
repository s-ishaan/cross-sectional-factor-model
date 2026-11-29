"""
End-to-End Quantitative Strategy Pipeline Orchestrator.

Binds all six modular subsystems—ingestion/delisting adjustment, point-in-time
universe selection, cross-sectional feature engineering, non-anticipatory target
labeling, purged walk-forward ML, dollar-neutral quantile portfolio construction,
drift-adjusted friction simulation, and performance attribution—into a single
reproducible execution engine.
"""

from __future__ import annotations

import io
import json
import logging
import warnings
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.delisting import CRSPDelistingAdjuster
from src.data.universe import PointInTimeUniverse
from src.data.wrds_fetcher import WRDSFetcher
from src.evaluation.alphalens_adapter import AlphalensAdapter
from src.evaluation.metrics import PerformanceAttribution
from src.features.engine import CrossSectionalFeatureEngine
from src.models.walk_forward import WalkForwardModelEngine
from src.portfolio.allocator import QuantilePortfolioAllocator
from src.portfolio.simulator import BacktestSimulator, TransactionCostModel
from src.validation.splitters import PurgedWalkForwardCV
from src.validation.target import ForwardReturnTargetBuilder

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration parameters for the end-to-end quantitative strategy pipeline."""

    # Data ingestion
    data_path: Optional[Union[str, Path]] = "raw_crsp_data.parquet"
    use_wrds: bool = False
    start_date: str = "2014-01-01"
    end_date: str = "2024-12-31"
    wrds_username: Optional[str] = None
    wrds_cache_dir: Union[str, Path] = "data/raw"
    force_reload: bool = False

    # Universe construction & delisting
    target_size: int = 500
    min_price: float = 5.0
    min_history_days: int = 252
    exchange_sensitive_delist: bool = False

    # Feature engineering
    lookback_windows: tuple[int, ...] = (5, 21, 63, 252)
    winsor_quantiles: tuple[float, float] = (0.01, 0.99)
    feature_cols: Optional[list[str]] = None

    # Target construction
    holding_period: int = 5
    num_quantiles: int = 10
    execution_lag: int = 1

    # Walk-forward cross-validation
    n_splits: int = 5
    purge_holding_period: Optional[int] = None
    embargo_days: int = 0
    min_train_dates: Optional[int] = None

    # LightGBM model hyperparameters
    n_estimators: int = 100
    learning_rate: float = 0.05
    max_depth: int = 4
    min_child_samples: int = 20
    random_state: int = 42

    # Portfolio construction
    top_quantile: Optional[int] = None
    bottom_quantile: int = 0
    weighting_scheme: str = "equal"
    gross_leverage: float = 1.0
    auto_adjust_quantiles: bool = True

    # Execution & transaction cost simulation
    aum: float = 100_000_000.0
    fee_rate: float = 5e-4
    impact_coeff: float = 0.10
    borrow_rate: float = 0.0050
    max_participation: float = 0.015
    liquidity_mode: str = "warn"

    # Attribution & output
    risk_free_rate: float = 0.0
    mar: float = 0.0
    trading_days_per_year: int = 252
    run_alphalens: bool = True
    alphalens_periods: tuple[int, ...] = (1, 5, 10)
    output_dir: Union[str, Path] = "reports"
    save_artifacts: bool = True
    print_report: bool = True

    def __post_init__(self) -> None:
        if self.purge_holding_period is None:
            self.purge_holding_period = self.holding_period
        if self.top_quantile is None:
            self.top_quantile = self.num_quantiles - 1

        if len(self.winsor_quantiles) != 2:
            raise ValueError("winsor_quantiles must be a (lower, upper) 2-tuple.")
        lq, uq = self.winsor_quantiles
        if not (0.0 <= lq < uq <= 1.0):
            raise ValueError(
                f"winsor_quantiles must satisfy 0.0 <= lower < upper <= 1.0; got {self.winsor_quantiles}."
            )
        if self.holding_period < 1:
            raise ValueError("holding_period must be >= 1.")
        if self.execution_lag < 0:
            raise ValueError("execution_lag must be >= 0.")
        if self.num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2.")
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if self.aum <= 0.0:
            raise ValueError("aum must be strictly positive.")
        if self.target_size < 1:
            raise ValueError("target_size must be >= 1.")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/pathlib objects into strict RFC 8259 JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return [_to_json_safe(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


class SystematicTradingPipeline:
    """Unified orchestrator binding all Phase 1 and Phase 2 quantitative subsystems."""

    _COLUMN_ALIASES: dict[str, str] = {
        "close": "prc",
        "return": "ret",
        "volume": "vol",
        "shares_outstanding": "shrout",
    }

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        """Initialize the pipeline orchestrator with a PipelineConfig."""
        self.config = config if config is not None else PipelineConfig()

    @classmethod
    def _normalize_raw_dsf(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize standalone or WRDS CRSP daily stock frames into canonical columns."""
        if isinstance(df.index, pd.MultiIndex) and {"date", "permno"}.issubset(
            set(df.index.names)
        ):
            panel = df.reset_index()
        elif {"date", "permno"}.issubset(set(df.columns)):
            panel = df.copy()
        else:
            raise ValueError(
                "Input market panel must contain ['date', 'permno'] as MultiIndex levels or columns."
            )

        rename_map = {
            src: dst
            for src, dst in cls._COLUMN_ALIASES.items()
            if src in panel.columns and dst not in panel.columns
        }
        if rename_map:
            panel = panel.rename(columns=rename_map)

        if "ret" not in panel.columns and "ret_adj" in panel.columns:
            panel["ret"] = panel["ret_adj"]

        required = {"date", "permno", "prc", "vol"}
        missing = required - set(panel.columns)
        if missing:
            raise ValueError(
                f"Input data is missing required columns (after alias mapping): {sorted(missing)}"
            )
        if "ret" not in panel.columns:
            raise ValueError("Input data must contain 'ret', 'return', or 'ret_adj'.")

        panel = panel.dropna(subset=["date", "permno"]).copy()
        panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
        panel["permno"] = pd.to_numeric(panel["permno"], errors="coerce")
        panel = panel.dropna(subset=["permno"]).copy()
        panel["permno"] = panel["permno"].astype("int64")

        for col in ("prc", "ret", "ret_adj", "vol", "shrout", "retx"):
            if col in panel.columns:
                panel[col] = pd.to_numeric(panel[col], errors="coerce").astype("float64")

        if panel.duplicated(subset=["date", "permno"]).any():
            panel = panel.drop_duplicates(subset=["date", "permno"], keep="last")

        return panel.sort_values(["date", "permno"]).reset_index(drop=True)

    @staticmethod
    def _load_parquet_or_dir(path: Path) -> dict[str, pd.DataFrame]:
        """Load either a multi-table WRDS parquet directory or a single parquet/csv file."""
        if not path.exists():
            raise FileNotFoundError(f"Data source path does not exist: {path}")

        if path.is_dir():
            dsf_path = path / "crsp_dsf.parquet"
            if not dsf_path.exists():
                raise FileNotFoundError(
                    f"Directory {path} does not contain expected 'crsp_dsf.parquet'."
                )
            tables: dict[str, pd.DataFrame] = {"dsf": pd.read_parquet(dsf_path)}
            for name, fname in (
                ("stocknames", "crsp_stocknames.parquet"),
                ("dsedelist", "crsp_dsedelist.parquet"),
                ("dsi", "crsp_dsi.parquet"),
            ):
                candidate = path / fname
                if candidate.exists():
                    tables[name] = pd.read_parquet(candidate)
            return tables

        if path.suffix.lower() == ".csv":
            df_dsf = pd.read_csv(path)
        else:
            df_dsf = pd.read_parquet(path)

        tables = {"dsf": df_dsf}
        if path.name == "crsp_dsf.parquet":
            for name, fname in (
                ("stocknames", "crsp_stocknames.parquet"),
                ("dsedelist", "crsp_dsedelist.parquet"),
                ("dsi", "crsp_dsi.parquet"),
            ):
                candidate = path.parent / fname
                if candidate.exists():
                    tables[name] = pd.read_parquet(candidate)
        return tables

    def ingest_and_adjust(
        self,
        raw_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]] = None,
    ) -> pd.DataFrame:
        """Step 1: Ingest raw CRSP data, apply delisting adjustments, and filter PIT universe."""
        if raw_data is not None:
            if isinstance(raw_data, pd.DataFrame):
                tables: dict[str, pd.DataFrame] = {"dsf": raw_data}
            elif isinstance(raw_data, dict):
                if "dsf" not in raw_data:
                    raise ValueError("raw_data dict must contain a 'dsf' DataFrame.")
                tables = raw_data
            else:
                raise TypeError(f"Unsupported raw_data type: {type(raw_data)}")
        elif self.config.use_wrds:
            fetcher = WRDSFetcher(
                output_dir=self.config.wrds_cache_dir,
                wrds_username=self.config.wrds_username,
            )
            tables = fetcher.fetch_all(
                start_date=self.config.start_date,
                end_date=self.config.end_date,
                force_reload=self.config.force_reload,
            )
        else:
            if self.config.data_path is None:
                raise ValueError("data_path must be specified when use_wrds is False.")
            tables = self._load_parquet_or_dir(Path(self.config.data_path))

        df_dsf = self._normalize_raw_dsf(tables["dsf"])
        df_dsedelist = tables.get("dsedelist")
        df_stocknames = tables.get("stocknames")

        # Apply CRSP delisting return adjustment when delisting table is available
        if df_dsedelist is not None and not df_dsedelist.empty:
            logger.info("Applying CRSP delisting return adjustments (%d records).", len(df_dsedelist))
            adjuster = CRSPDelistingAdjuster(
                exchange_sensitive=self.config.exchange_sensitive_delist
            )
            df_dsf = adjuster.apply_delisting_returns(
                df_dsf=df_dsf,
                df_dsedelist=df_dsedelist,
                df_stocknames=df_stocknames,
            )
        elif "ret_adj" not in df_dsf.columns:
            logger.info("No delisting table found; defaulting ret_adj = ret.")
            df_dsf["ret_adj"] = df_dsf["ret"]

        # Apply point-in-time annual December reconstitution when stocknames metadata is available
        if df_stocknames is not None and not df_stocknames.empty:
            if "shrout" not in df_dsf.columns:
                logger.warning(
                    "stocknames provided without 'shrout' in dsf; skipping PointInTimeUniverse."
                )
            else:
                universe_engine = PointInTimeUniverse(
                    df_dsf=df_dsf,
                    df_stocknames=df_stocknames,
                    target_size=self.config.target_size,
                    min_price=self.config.min_price,
                    min_history_days=self.config.min_history_days,
                )
                membership = universe_engine.get_daily_membership()
                if not membership.empty:
                    active_idx = membership.index[membership["in_universe"].astype(bool)]
                    df_indexed = df_dsf.set_index(["date", "permno"]).sort_index()
                    df_filtered = df_indexed.loc[df_indexed.index.intersection(active_idx)]
                    logger.info(
                        "Point-in-time universe filtered panel: %d -> %d rows.",
                        len(df_dsf),
                        len(df_filtered),
                    )
                    return df_filtered.sort_index()
                logger.warning(
                    "PointInTimeUniverse produced empty membership (likely insufficient December "
                    "reconstitution span); retaining full ingested panel."
                )
        else:
            logger.info(
                "Standalone dataset mode (no stocknames metadata); retaining all %d observations.",
                len(df_dsf),
            )

        return df_dsf.set_index(["date", "permno"]).sort_index()

    def engineer_features(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Step 2: Generate cumulative return index, raw factors, winsorization, and Z-scores."""
        feature_engine = CrossSectionalFeatureEngine(
            ret_col="ret_adj",
            prc_col="prc",
            vol_col="vol",
            lower_q=self.config.winsor_quantiles[0],
            upper_q=self.config.winsor_quantiles[1],
        )
        return feature_engine.generate_feature_panel(panel)

    def _resolve_quantile_params(self, panel: pd.DataFrame) -> tuple[int, int, int, int]:
        """Resolve effective quantile bucket count and long/short cutoff indices."""
        counts_per_date = panel.groupby(level="date").size()
        median_n = int(counts_per_date.median()) if not counts_per_date.empty else 0

        if median_n < 2:
            raise ValueError(
                f"Cross-section must contain at least 2 assets per date; observed median N={median_n}."
            )

        requested_q = self.config.num_quantiles
        if self.config.auto_adjust_quantiles and median_n < 50:
            eff_q = max(2, min(3, median_n))
            if eff_q != requested_q:
                logger.info(
                    "Cross-section median size N=%d < 50; dynamically adjusting quantiles %d -> %d.",
                    median_n,
                    requested_q,
                    eff_q,
                )
        elif median_n < requested_q:
            eff_q = max(2, min(3, median_n))
            logger.warning(
                "Cross-section median size N=%d < requested num_quantiles=%d; adjusting to %d.",
                median_n,
                requested_q,
                eff_q,
            )
        else:
            eff_q = requested_q

        if self.config.top_quantile is None or self.config.top_quantile >= eff_q or (
            eff_q != requested_q and self.config.top_quantile == requested_q - 1
        ):
            eff_top = eff_q - 1
        else:
            eff_top = self.config.top_quantile

        eff_bottom = self.config.bottom_quantile
        if eff_bottom >= eff_q or eff_bottom == eff_top:
            eff_bottom = 0 if eff_top != 0 else eff_q - 1

        return median_n, eff_q, eff_top, eff_bottom

    def build_targets(
        self, feat_panel: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Step 3: Construct execution-lagged forward returns and ordinal quantile targets."""
        median_n, eff_q, eff_top, eff_bottom = self._resolve_quantile_params(feat_panel)

        target_builder = ForwardReturnTargetBuilder(
            holding_period=self.config.holding_period,
            execution_lag=self.config.execution_lag,
            num_quantiles=eff_q,
        )
        target_panel = target_builder.build_target_panel(feat_panel)
        resolved = {
            "median_assets_per_date": median_n,
            "effective_quantiles": eff_q,
            "top_quantile": eff_top,
            "bottom_quantile": eff_bottom,
        }
        return target_panel, resolved

    def train_and_predict(
        self, target_panel: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, Any], WalkForwardModelEngine]:
        """Step 4: Run purged walk-forward LightGBM training and evaluate daily Spearman IC."""
        cv = PurgedWalkForwardCV(
            n_splits=self.config.n_splits,
            holding_period=int(
                self.config.purge_holding_period
                if self.config.purge_holding_period is not None
                else self.config.holding_period
            ),
            embargo_days=self.config.embargo_days,
            min_train_dates=self.config.min_train_dates,
        )
        estimator = lgb.LGBMRegressor(
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            min_child_samples=self.config.min_child_samples,
            random_state=self.config.random_state,
            verbosity=-1,
        )
        model_engine = WalkForwardModelEngine(
            estimator=estimator,
            cv_splitter=cv,
            feature_cols=self.config.feature_cols,
            target_col="target_quantile",
        )
        raw_results = model_engine.fit_predict(target_panel)
        ic_summary = model_engine.evaluate_ic(raw_results)
        oof_preds = model_engine.get_out_of_fold_predictions(raw_results)
        return oof_preds, ic_summary, model_engine

    @staticmethod
    def _align_signals_for_execution(
        oof_preds: pd.DataFrame,
        market_panel: pd.DataFrame,
        execution_lag: int,
    ) -> pd.DataFrame:
        """Shift signal dates forward by execution_lag trading days and filter active assets."""
        if execution_lag == 0 or oof_preds.empty:
            return oof_preds

        market_dates = np.sort(
            pd.to_datetime(market_panel.index.get_level_values("date").unique()).to_numpy()
        )
        if len(market_dates) <= execution_lag:
            return oof_preds.iloc[0:0].copy()

        date_map = {
            pd.Timestamp(market_dates[i]): pd.Timestamp(market_dates[i + execution_lag])
            for i in range(len(market_dates) - execution_lag)
        }

        lagged = oof_preds.reset_index().copy()
        lagged["signal_date"] = pd.to_datetime(lagged["date"])
        lagged["date"] = lagged["signal_date"].map(date_map)
        lagged = lagged.dropna(subset=["date"]).copy()
        if lagged.empty:
            return oof_preds.iloc[0:0].copy()

        lagged["date"] = pd.to_datetime(lagged["date"]).astype("datetime64[ns]")
        lagged["permno"] = lagged["permno"].astype("int64")
        lagged = lagged.set_index(["date", "permno"]).sort_index()

        if "ret_adj" in market_panel.columns:
            active_idx = market_panel.index[market_panel["ret_adj"].notna()]
        else:
            active_idx = market_panel.index
        return lagged.loc[lagged.index.intersection(active_idx)].sort_index()

    def allocate_portfolio(
        self,
        oof_preds: pd.DataFrame,
        num_quantiles: int,
        top_quantile: int,
        bottom_quantile: int,
        market_panel: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Step 5: Lag signals to execution date (t + execution_lag) and allocate weights."""
        exec_signals = oof_preds
        if market_panel is not None and self.config.execution_lag > 0:
            exec_signals = self._align_signals_for_execution(
                oof_preds=oof_preds,
                market_panel=market_panel,
                execution_lag=self.config.execution_lag,
            )

        allocator = QuantilePortfolioAllocator(
            num_quantiles=num_quantiles,
            top_quantile=top_quantile,
            bottom_quantile=bottom_quantile,
            weighting_scheme=self.config.weighting_scheme,
            gross_leverage=self.config.gross_leverage,
        )
        return allocator.allocate(exec_signals)

    def simulate_backtest(
        self,
        weights_panel: pd.DataFrame,
        market_panel: pd.DataFrame,
    ) -> dict[str, Any]:
        """Step 6: Simulate passive drift, rebalancing turnover, and 3-component friction."""
        cost_model = TransactionCostModel(
            fee_rate=self.config.fee_rate,
            impact_coeff=self.config.impact_coeff,
            aum=self.config.aum,
            borrow_rate=self.config.borrow_rate,
            max_participation=self.config.max_participation,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        simulator = BacktestSimulator(
            cost_model=cost_model,
            liquidity_mode=self.config.liquidity_mode,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        return simulator.run(
            weights=weights_panel,
            returns=market_panel,
            daily_volatility=market_panel,
            adv=market_panel,
            weight_col="weight",
            return_col="ret_adj",
            volatility_col="vol_21d",
            adv_col="adv_21d",
            volatility_is_annualized=True,
        )

    def evaluate_performance(
        self,
        sim_output: dict[str, Any],
        oof_preds: pd.DataFrame,
        market_panel: pd.DataFrame,
        num_quantiles: int,
    ) -> dict[str, Any]:
        """Step 7: Compute gross vs. net attribution, drawdowns, and optional Alphalens metrics."""
        attribution_engine = PerformanceAttribution(
            risk_free_rate=self.config.risk_free_rate,
            mar=self.config.mar,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        attribution = attribution_engine.evaluate(sim_output)

        alphalens_summary: Optional[dict[str, Any]] = None
        if self.config.run_alphalens:
            try:
                adapter = AlphalensAdapter(
                    periods=self.config.alphalens_periods,
                    quantiles=num_quantiles,
                    max_loss=1.0,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with redirect_stdout(io.StringIO()):
                        factor_data = adapter.build_factor_data(
                            oof_preds, market_panel, price_col="cum_ret_index"
                        )
                        al_metrics = adapter.compute_factor_metrics(factor_data)
                alphalens_summary = {
                    "mean_ic_by_horizon": {
                        str(k): float(v) for k, v in al_metrics["mean_ic"].items()
                    },
                    "n_clean_observations": int(len(factor_data)),
                }
            except Exception as exc:
                logger.warning("Alphalens multi-horizon evaluation skipped: %s", exc)

        attribution["alphalens"] = alphalens_summary
        return attribution

    def serialize_artifacts(
        self,
        output_dir: Path,
        oof_preds: pd.DataFrame,
        weights_panel: pd.DataFrame,
        sim_output: dict[str, Any],
        ic_summary: dict[str, Any],
        attribution: dict[str, Any],
        effective_params: dict[str, Any],
    ) -> dict[str, Path]:
        """Step 8: Persist predictions, weights, daily performance, and JSON telemetry."""
        output_dir.mkdir(parents=True, exist_ok=True)

        pred_path = output_dir / "predictions.parquet"
        weights_path = output_dir / "weights.parquet"
        perf_path = output_dir / "daily_performance.csv"
        metrics_path = output_dir / "metrics_summary.json"

        oof_preds.to_parquet(pred_path)
        weights_panel.to_parquet(weights_path)

        daily_perf = sim_output["daily_summary"].copy()
        daily_perf["cum_gross_index"] = attribution["cumulative_gross_index"].reindex(
            daily_perf.index
        )
        daily_perf["cum_net_index"] = attribution["cumulative_net_index"].reindex(
            daily_perf.index
        )
        daily_perf.to_csv(perf_path)

        violations_df = sim_output["liquidity_violations"]
        max_part = float(daily_perf["max_participation_ratio"].max()) if not daily_perf.empty else 0.0

        config_dict = asdict(self.config)
        summary_payload = {
            "config": config_dict,
            "effective_params": effective_params,
            "signal_ic": {
                "mean_ic": ic_summary["mean_ic"],
                "std_ic": ic_summary["std_ic"],
                "icir": ic_summary["icir"],
                "positive_ic_ratio": ic_summary["positive_ic_ratio"],
                "n_valid_dates": ic_summary["n_valid_dates"],
                "fold_metrics": ic_summary.get("fold_metrics"),
            },
            "gross": attribution["gross"],
            "net": attribution["net"],
            "cost_decomposition": attribution["cost_decomposition"],
            "liquidity": {
                "n_total_violations": int(len(violations_df)),
                "max_participation_ratio": max_part,
            },
            "alphalens": attribution.get("alphalens"),
        }

        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(_to_json_safe(summary_payload), f, indent=2, allow_nan=False)

        return {
            "predictions": pred_path,
            "weights": weights_path,
            "daily_performance": perf_path,
            "metrics_summary": metrics_path,
        }

    @staticmethod
    def _fmt_pct(val: float, decimals: int = 2) -> str:
        return f"{val * 100:.{decimals}f}%" if np.isfinite(val) else "N/A"

    @staticmethod
    def _fmt_num(val: float, decimals: int = 4) -> str:
        return f"{val:.{decimals}f}" if np.isfinite(val) else "N/A"

    def format_tear_sheet(
        self,
        oof_preds: pd.DataFrame,
        ic_summary: dict[str, Any],
        sim_output: dict[str, Any],
        attribution: dict[str, Any],
        effective_params: dict[str, Any],
        artifacts: dict[str, Path],
    ) -> str:
        """Render an institutional ASCII tear sheet summarizing IC, risk, and friction."""
        daily_summary = sim_output["daily_summary"]
        if not daily_summary.empty:
            start_str = daily_summary.index.min().strftime("%Y-%m-%d")
            end_str = daily_summary.index.max().strftime("%Y-%m-%d")
        else:
            dates = oof_preds.index.get_level_values("date")
            start_str = dates.min().strftime("%Y-%m-%d")
            end_str = dates.max().strftime("%Y-%m-%d")
        n_assets = effective_params["median_assets_per_date"]
        eff_q = effective_params["effective_quantiles"]
        eff_top = effective_params["top_quantile"]
        eff_bot = effective_params["bottom_quantile"]

        gross = attribution["gross"]
        net = attribution["net"]
        cost = attribution["cost_decomposition"]
        n_viol = len(sim_output["liquidity_violations"])
        max_part = float(daily_summary["max_participation_ratio"].max()) if not daily_summary.empty else 0.0

        width = 78
        border = "=" * width
        divider = "-" * width

        lines = [
            border,
            "SYSTEMATIC CROSS-SECTIONAL EQUITY ALPHA - INSTITUTIONAL TEAR SHEET".center(width),
            border,
            f"  Evaluation Window : {start_str} to {end_str} ({gross['n_days']} active days)",
            f"  Cross-Section     : Median N={n_assets} assets/day | Quantiles={eff_q} (L:{eff_top} / S:{eff_bot})",
            f"  Strategy Setup    : Horizon={self.config.holding_period}D | Lag={self.config.execution_lag}D | Splits={self.config.n_splits} | AUM=${self.config.aum:,.0f}",
            divider,
            "  1. WALK-FORWARD SIGNAL EFFICACY (OUT-OF-FOLD SPEARMAN IC)",
            divider,
            f"  Mean Daily IC     : {self._fmt_num(ic_summary['mean_ic'], 4):>10}    IC Std (Daily)  : {self._fmt_num(ic_summary['std_ic'], 4):>10}",
            f"  ICIR (Daily)      : {self._fmt_num(ic_summary['icir'], 4):>10}    Positive IC %   : {self._fmt_pct(ic_summary['positive_ic_ratio'], 2):>10}",
        ]

        fold_df = ic_summary.get("fold_metrics")
        if isinstance(fold_df, pd.DataFrame) and not fold_df.empty:
            lines.append("  Fold Breakdown    :")
            for _, row in fold_df.iterrows():
                lines.append(
                    f"    Fold {int(row['fold']):<2d}         : Mean IC={self._fmt_num(row['mean_ic'], 4):>8} | "
                    f"ICIR={self._fmt_num(row['icir'], 4):>8} | Pos={self._fmt_pct(row['positive_ic_ratio'], 1):>6} "
                    f"({int(row['n_valid_dates'])}d)"
                )

        lines.extend(
            [
                divider,
                "  2. PORTFOLIO PERFORMANCE ATTRIBUTION (GROSS VS. NET)",
                divider,
                f"  {'Metric':<30} {'Gross':>18} {'Net':>18}",
                f"  {'-' * 30} {'-' * 18} {'-' * 18}",
                f"  {'Cumulative Return':<30} {self._fmt_pct(gross['cumulative_return']):>18} {self._fmt_pct(net['cumulative_return']):>18}",
                f"  {'Annualized Return':<30} {self._fmt_pct(gross['annualized_return']):>18} {self._fmt_pct(net['annualized_return']):>18}",
                f"  {'Annualized Volatility':<30} {self._fmt_pct(gross['annualized_volatility']):>18} {self._fmt_pct(net['annualized_volatility']):>18}",
                f"  {'Sharpe Ratio':<30} {self._fmt_num(gross['sharpe_ratio'], 3):>18} {self._fmt_num(net['sharpe_ratio'], 3):>18}",
                f"  {'Sortino Ratio':<30} {self._fmt_num(gross['sortino_ratio'], 3):>18} {self._fmt_num(net['sortino_ratio'], 3):>18}",
                f"  {'Max Drawdown':<30} {self._fmt_pct(gross['max_drawdown']):>18} {self._fmt_pct(net['max_drawdown']):>18}",
                f"  {'Calmar Ratio':<30} {self._fmt_num(gross['calmar_ratio'], 3):>18} {self._fmt_num(net['calmar_ratio'], 3):>18}",
                f"  {'Daily Hit Rate':<30} {self._fmt_pct(gross['hit_rate']):>18} {self._fmt_pct(net['hit_rate']):>18}",
                divider,
                "  3. TURNOVER, FRICTION DRAG & LIQUIDITY TELEMETRY",
                divider,
                f"  Mean Daily Turnover : {self._fmt_pct(cost['mean_daily_turnover']):>10}    Annualized Turn : {self._fmt_pct(cost['annualized_turnover'], 1):>10}",
                f"  Linear Fee Drag/yr  : {self._fmt_num(cost['annualized_fee_drag_bps'], 1):>7} bps    Market Impact/yr: {self._fmt_num(cost['annualized_impact_drag_bps'], 1):>7} bps",
                f"  Short Borrow Drag/yr: {self._fmt_num(cost['annualized_borrow_drag_bps'], 1):>7} bps    Total Cost Drag : {self._fmt_num(cost['annualized_total_cost_drag_bps'], 1):>7} bps",
                f"  ADV Limit Breaches  : {n_viol:>10d}    Max Participation: {self._fmt_pct(max_part, 2):>9}",
            ]
        )

        al_summary = attribution.get("alphalens")
        if al_summary and al_summary.get("mean_ic_by_horizon"):
            horizons_str = " | ".join(
                f"{k}: {self._fmt_num(v, 4)}"
                for k, v in al_summary["mean_ic_by_horizon"].items()
            )
            lines.extend(
                [
                    divider,
                    "  4. ALPHALENS MULTI-HORIZON IC",
                    divider,
                    f"  {horizons_str}",
                ]
            )

        if artifacts:
            lines.extend([divider, "  5. EXPORTED ARTIFACTS", divider])
            for name, path in artifacts.items():
                lines.append(f"  {name:<18}: {path}")

        lines.append(border)
        return "\n".join(lines)

    def run(
        self,
        raw_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]] = None,
    ) -> dict[str, Any]:
        """Execute all 8 stages of the systematic cross-sectional trading pipeline."""
        logger.info("[Step 1/8] Ingesting market data and applying delisting/universe filters...")
        market_panel = self.ingest_and_adjust(raw_data=raw_data)

        logger.info("[Step 2/8] Engineering cross-sectional features and Z-scores...")
        feature_panel = self.engineer_features(market_panel)

        logger.info("[Step 3/8] Building non-anticipatory forward return quantile targets...")
        target_panel, effective_params = self.build_targets(feature_panel)

        logger.info(
            "[Step 4/8] Running %d-fold purged walk-forward LightGBM validation...",
            self.config.n_splits,
        )
        oof_preds, ic_summary, model_engine = self.train_and_predict(target_panel)

        logger.info(
            "[Step 5/8] Allocating dollar-neutral quantile portfolio (K=%d, L=%d, S=%d, lag=%dD)...",
            effective_params["effective_quantiles"],
            effective_params["top_quantile"],
            effective_params["bottom_quantile"],
            self.config.execution_lag,
        )
        weights_panel = self.allocate_portfolio(
            oof_preds,
            num_quantiles=effective_params["effective_quantiles"],
            top_quantile=effective_params["top_quantile"],
            bottom_quantile=effective_params["bottom_quantile"],
            market_panel=target_panel,
        )

        logger.info(
            "[Step 6/8] Simulating drift-adjusted execution & transaction costs (AUM=$%s)...",
            f"{self.config.aum:,.0f}",
        )
        sim_output = self.simulate_backtest(weights_panel, target_panel)

        logger.info("[Step 7/8] Computing gross vs. net performance attribution...")
        attribution = self.evaluate_performance(
            sim_output=sim_output,
            oof_preds=oof_preds,
            market_panel=target_panel,
            num_quantiles=effective_params["effective_quantiles"],
        )

        artifacts: dict[str, Path] = {}
        if self.config.save_artifacts:
            logger.info("[Step 8/8] Serializing pipeline artifacts to %s...", self.config.output_dir)
            artifacts = self.serialize_artifacts(
                output_dir=Path(self.config.output_dir),
                oof_preds=oof_preds,
                weights_panel=weights_panel,
                sim_output=sim_output,
                ic_summary=ic_summary,
                attribution=attribution,
                effective_params=effective_params,
            )
        else:
            logger.info("[Step 8/8] Artifact serialization skipped (save_artifacts=False).")

        tear_sheet = self.format_tear_sheet(
            oof_preds=oof_preds,
            ic_summary=ic_summary,
            sim_output=sim_output,
            attribution=attribution,
            effective_params=effective_params,
            artifacts=artifacts,
        )
        if self.config.print_report:
            print(tear_sheet)

        return {
            "config": self.config,
            "effective_params": effective_params,
            "market_panel": market_panel,
            "feature_panel": feature_panel,
            "target_panel": target_panel,
            "predictions": oof_preds,
            "ic_summary": ic_summary,
            "model_engine": model_engine,
            "weights": weights_panel,
            "simulation": sim_output,
            "attribution": attribution,
            "artifacts": artifacts,
            "tear_sheet": tear_sheet,
        }


CrossSectionalAlphaPipeline = SystematicTradingPipeline
