"""
End-to-End Phase 3.5 Quantitative Equity Research Pipeline Orchestrator.

Binds all Phase 3.5 subsystems into a reproducible, leak-free research engine:
    1. WRDS / local Parquet ingestion (`crsp.dsf`, `crsp.stocknames`, `crsp.dsedelist`,
       `crsp.dsi.vwretd`, `ff.factors_daily.rf`), strict Shumway delisting adjustment
       with UNRESOLVED audit logging, and Point-in-Time CRSP Top-500 universe selection.
    2. Calendar-aligned 5-factor feature engineering (`mom_12_1`, `rev_1m`, `vol_63d`,
       `beta_252d`, `turnover_21d`), daily MAD winsorization, Z-scoring, and mean
       (`z=0`) imputation with missingness indicators.
    3. Continuous calendar-aligned forward targets (`t+1` close -> `t+6` close) with
       mid-horizon delisting cash settlement.
    4. Strict 6-trading-day purged regime schedule:
       - Development/Tuning: 2015-2021 (4 expanding folds validating 2018-2021)
       - Quarantined Validation: 2022-2023
       - Held-Out Final Test: 2024-01-02 to 2024-12-20 (locked by default)
    5. Model & benchmark suite: Constrained LightGBM, Tuned Ridge, Standalone 12-1
       Momentum, Aligned 5-Factor Heuristic, and Top-500 Cap-Weighted Universe.
    6. 5-overlapping-cohort Option B L/S & Long-Only simulation (`use_market_impact=False`).
    7. Daily `rf` excess returns, Circular Block Bootstrap, and M=5 Newey-West HAC + BH/BY FDR.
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

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data.delisting import CRSPDelistingAdjuster
from src.data.universe import PointInTimeUniverse
from src.data.ciz_fetcher import CIZWRDSFetcher
from src.data.wrds_fetcher import WRDSFetcher
from src.evaluation.alphalens_adapter import AlphalensAdapter
from src.evaluation.bootstrap import CircularBlockBootstrap
from src.evaluation.attribution import factor_regression
from src.evaluation.fdr import MultipleTestingEvaluator, compute_newey_west_hac_se
from src.evaluation.metrics import PerformanceAttribution
from src.features.engine import CrossSectionalFeatureEngine
from src.models.benchmarks import (
    AlignedFiveFactorHeuristic,
    CapWeightedUniverseBenchmark,
    StandaloneMomentumBenchmark,
)
from src.models.walk_forward import (
    ConstrainedLightGBMTuner,
    RidgeTuner,
    WalkForwardModelEngine,
)
from src.portfolio.allocator import QuantilePortfolioAllocator
from src.portfolio.simulator import BacktestSimulator, TransactionCostModel
from src.validation.splitters import ResearchScheduleSplitter
from src.validation.target import ForwardReturnTargetBuilder

logger = logging.getLogger(__name__)


PROFILES: dict[str, dict[str, Any]] = {
    "v1": {},
    "v2": {
        # Review fixes, decided before any 2025 data was seen.
        "tie_break": "split",
        "trim_period_end": True,
        "early_stopping_holdout_days": 252,
        "skip_entry_on_delisting_day": True,
        "h5_benchmark": "equal",
        "primary_paired_test": True,
        "factor_attribution": True,
        # Schedule: tuning 2015-2021, validation 2022-2023, 2024 used only for training,
        # one held-out test year 2025.
        "end_date": "2025-12-31",
        "test_start": "2025-01-02",
        "test_end": "2025-12-31",
        # Addendum 1 (2026-12-20, before any 2025 data was downloaded): CRSP stopped
        # updating the legacy SIZ tables after December 2024, so v2 reads every year
        # from the CIZ tables. Only the data source changes; see PREREGISTRATION_V2.md.
        "crsp_format": "ciz",
    },
}


@dataclass
class PipelineConfig:
    """Configuration parameters for the frozen Phase 3.5 research pipeline."""

    # Data ingestion
    data_path: Optional[Union[str, Path]] = "data/raw"
    use_wrds: bool = False
    start_date: str = "2014-01-01"
    end_date: str = "2024-12-31"
    wrds_username: Optional[str] = None
    wrds_cache_dir: Union[str, Path] = "data/raw"
    force_reload: bool = False
    crsp_format: str = "siz"  # "siz" (legacy, ends Dec 2024) or "ciz" (Flat File Format 2.0)

    # Universe construction & delisting
    target_size: int = 500
    min_price: float = 5.0
    min_history_days: int = 252
    require_pit_universe: bool = True
    exchange_sensitive_delist: bool = True
    delisting_sensitivity: str = "shumway"

    # Feature & target construction
    holding_period: int = 5
    execution_lag: int = 1
    purge_days: int = 6
    mad_k: float = 5.0
    mad_scale: float = 1.4826
    winsor_quantiles: tuple[float, float] = (0.01, 0.99)

    # Regime schedule & 2024 test lock
    run_final_test: bool = False
    dev_start: str = "2015-01-01"
    dev_end: str = "2021-12-31"
    dev_val_years: tuple[int, ...] = (2018, 2019, 2020, 2021)
    val_start: str = "2022-01-01"
    val_end: str = "2023-12-31"
    test_start: str = "2024-01-02"
    test_end: str = "2024-12-20"

    # Model hyperparameters
    lgb_depth_leaves_grid: Optional[dict[int, tuple[int, ...]]] = None
    lgb_min_child_samples_grid: tuple[int, ...] = (250, 500, 1000)
    lgb_learning_rate_grid: tuple[float, ...] = (0.01, 0.03, 0.05)
    lgb_n_estimators: int = 1000
    lgb_early_stopping_rounds: int = 50
    ridge_alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    random_state: int = 42
    n_jobs: int = -1

    # Portfolio & execution friction
    num_quantiles: int = 5
    tie_break: str = "permno"
    n_cohorts: int = 5
    fee_rate: float = 5e-4
    borrow_rate: float = 0.0050
    use_market_impact: bool = False
    impact_coeff: float = 0.10
    aum: float = 100_000_000.0
    max_participation: float = 0.015
    liquidity_mode: str = "ignore"

    # Statistical inference & reporting
    bootstrap_block_length: int = 5
    bootstrap_n_boot: int = 10_000
    bootstrap_seed: int = 42
    nw_max_lags: int = 5
    fdr_alpha: float = 0.05
    risk_free_rate_fallback: Optional[float] = None
    mar: float = 0.0
    trading_days_per_year: int = 252
    run_alphalens: bool = False
    alphalens_periods: tuple[int, ...] = (1, 5, 10)
    output_dir: Union[str, Path] = "reports"
    save_artifacts: bool = True
    print_report: bool = True
    overwrite: bool = False

    # Version 2 methodology switches. Every default reproduces the published (v1) results;
    # PipelineConfig.for_profile("v2") turns them on together.
    profile: str = "v1"
    trim_period_end: bool = False
    early_stopping_holdout_days: Optional[int] = None
    skip_entry_on_delisting_day: bool = False
    h5_benchmark: str = "cap"
    primary_paired_test: bool = False
    factor_attribution: bool = False
    ic_alarm_threshold: Optional[float] = 0.15

    @classmethod
    def for_profile(cls, profile: str = "v1", **overrides: Any) -> "PipelineConfig":
        """'v1' reproduces the published 2015-2024 results. 'v2' applies the review fixes and
        moves the held-out test to 2025 (2024 becomes training data only)."""
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile '{profile}'; choose from {sorted(PROFILES)}.")
        return cls(**{**PROFILES[profile], "profile": profile, **overrides})

    def __post_init__(self) -> None:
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
        if self.purge_days < 0:
            raise ValueError("purge_days must be >= 0.")
        if self.num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2.")
        if self.tie_break not in ("permno", "split"):
            raise ValueError("tie_break must be 'permno' or 'split'.")
        if self.crsp_format not in ("siz", "ciz"):
            raise ValueError("crsp_format must be 'siz' or 'ciz'.")
        if self.h5_benchmark not in ("cap", "equal"):
            raise ValueError("h5_benchmark must be 'cap' or 'equal'.")
        if self.early_stopping_holdout_days is not None and self.early_stopping_holdout_days < 20:
            raise ValueError("early_stopping_holdout_days must be None or >= 20.")
        if self.n_cohorts < 1:
            raise ValueError("n_cohorts must be >= 1.")
        if self.aum <= 0.0:
            raise ValueError("aum must be strictly positive.")
        if self.target_size < 1:
            raise ValueError("target_size must be >= 1.")


def _run_metadata() -> dict[str, Any]:
    """Package versions, git commit and time of the run, saved with every result."""
    import datetime
    import importlib.metadata as md
    import platform
    import subprocess

    versions = {}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyarrow", "statsmodels"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    commit, dirty = None, None
    try:
        root = Path(__file__).resolve().parent.parent
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        pass
    return {
        "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": versions,
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
    }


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
        return [_to_json_safe(rec) for rec in obj.reset_index().to_dict(orient="records")]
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
    """Unified Phase 3.5 orchestrator across data, modeling, 5-cohort simulation, and inference."""

    _COLUMN_ALIASES: dict[str, str] = {
        "close": "prc",
        "return": "ret",
        "volume": "vol",
        "shares_outstanding": "shrout",
    }

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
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

        n_dup = int(panel.duplicated(subset=["date", "permno"]).sum())
        if n_dup:
            logger.warning("Input check: %d duplicated (date, permno) rows in the stock file; keeping the last of each.", n_dup)
            panel = panel.drop_duplicates(subset=["date", "permno"], keep="last")

        out = panel.sort_values(["date", "permno"]).reset_index(drop=True)
        out.attrs["n_duplicates_dropped"] = n_dup
        return out

    @staticmethod
    def _load_parquet_or_dir(path: Path) -> dict[str, pd.DataFrame]:
        """Load either a multi-table WRDS parquet directory or a single parquet/csv file."""
        if not path.exists():
            raise FileNotFoundError(f"Data source path does not exist: {path}")

        table_files = (
            ("stocknames", "crsp_stocknames.parquet"),
            ("dsedelist", "crsp_dsedelist.parquet"),
            ("dsi", "crsp_dsi.parquet"),
            ("ff_factors", "ff_factors_daily.parquet"),
            ("factors", "ff_carhart_daily.parquet"),
        )

        if path.is_dir():
            dsf_path = path / "crsp_dsf.parquet"
            if not dsf_path.exists():
                raise FileNotFoundError(
                    f"Directory {path} does not contain expected 'crsp_dsf.parquet'."
                )
            tables: dict[str, pd.DataFrame] = {"dsf": pd.read_parquet(dsf_path)}
            for name, fname in table_files:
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
            for name, fname in table_files:
                candidate = path.parent / fname
                if candidate.exists():
                    tables[name] = pd.read_parquet(candidate)
        return tables

    def ingest_and_adjust(
        self,
        raw_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]] = None,
    ) -> dict[str, Any]:
        """Step 1: Ingest CRSP/FF tables, apply delisting adjustment, and build PIT Top-500."""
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
            fetcher_cls = CIZWRDSFetcher if self.config.crsp_format == "ciz" else WRDSFetcher
            fetcher = fetcher_cls(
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
        input_checks = self._check_inputs(df_dsf, tables.get("dsi"))
        df_stocknames = tables.get("stocknames")
        df_dsedelist = tables.get("dsedelist")
        df_dsi = tables.get("dsi")
        df_ff = tables.get("ff_factors")

        if self.config.require_pit_universe:
            if df_stocknames is None or df_stocknames.empty:
                raise ValueError(
                    "Point-in-Time universe construction requires non-empty 'stocknames' metadata "
                    "(silent unfiltered fallback is disabled)."
                )
            if "shrout" not in df_dsf.columns:
                raise ValueError(
                    "Point-in-Time universe construction requires 'shrout' in 'dsf'."
                )

        if df_ff is None and self.config.risk_free_rate_fallback is None:
            raise ValueError(
                "Daily risk-free rate table 'ff_factors' (ff.factors_daily.rf) is required "
                "unless risk_free_rate_fallback is explicitly specified."
            )

        unresolved_log = pd.DataFrame()
        if df_dsedelist is not None and not df_dsedelist.empty:
            adjuster = CRSPDelistingAdjuster(
                exchange_sensitive=self.config.exchange_sensitive_delist,
                sensitivity=self.config.delisting_sensitivity,
            )
            df_dsf = adjuster.apply_delisting_returns(
                df_dsf=df_dsf,
                df_dsedelist=df_dsedelist,
                df_stocknames=df_stocknames,
            )
            unresolved_log = adjuster.get_unresolved_audit_log()
        elif "ret_adj" not in df_dsf.columns:
            df_dsf["ret_adj"] = df_dsf["ret"]

        if df_stocknames is not None and not df_stocknames.empty:
            universe_engine = PointInTimeUniverse(
                df_dsf=df_dsf,
                df_stocknames=df_stocknames,
                target_size=self.config.target_size,
                min_price=self.config.min_price,
                min_history_days=self.config.min_history_days,
                df_dsi=df_dsi,
            )
            membership = universe_engine.get_daily_membership()
            active_idx = membership.index[membership["in_universe"].astype(bool)]
            df_indexed = df_dsf.set_index(["date", "permno"]).sort_index()
            market_panel = df_indexed.loc[df_indexed.index.intersection(active_idx)].sort_index()
            univ_permnos = market_panel.index.get_level_values("permno").unique()
            history_panel = df_indexed.loc[
                df_indexed.index.get_level_values("permno").isin(univ_permnos)
            ].sort_index()
        else:
            market_panel = df_dsf.set_index(["date", "permno"]).sort_index()
            history_panel = market_panel

        return {
            "market_panel": market_panel,
            "history_panel": history_panel,
            "dsi": df_dsi,
            "ff_factors": df_ff,
            "factors": tables.get("factors"),
            "delisting_unresolved_log": unresolved_log,
            "input_checks": input_checks,
        }

    def engineer_features(
        self,
        market_panel: pd.DataFrame,
        df_dsi: Optional[pd.DataFrame] = None,
        history_panel: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Step 2: Engineer exact 5 factors using pre-PIT warm-up history, then PIT MAD + Z-score."""
        feature_engine = CrossSectionalFeatureEngine(
            ret_col="ret_adj",
            prc_col="prc",
            vol_col="vol",
            shrout_col="shrout",
            df_dsi=df_dsi,
            mad_k=self.config.mad_k,
            mad_scale=self.config.mad_scale,
            lower_q=self.config.winsor_quantiles[0],
            upper_q=self.config.winsor_quantiles[1],
        )
        if history_panel is None:
            return feature_engine.generate_feature_panel(market_panel, df_dsi=df_dsi)

        raw_hist = feature_engine.compute_raw_factors(history_panel, df_dsi=df_dsi)
        raw_pit = raw_hist.loc[raw_hist.index.intersection(market_panel.index)].sort_index()
        factor_cols = list(feature_engine.RAW_FACTOR_COLS)
        wins_pit = feature_engine.winsorize_cross_section(raw_pit, factor_cols=factor_cols)
        std_pit = feature_engine.standardize_cross_section(
            wins_pit,
            factor_cols=factor_cols,
            impute_missing=True,
            add_missing_indicators=True,
        )
        for col in factor_cols:
            raw_pit[f"{col}_z"] = std_pit[f"{col}_z"]
            raw_pit[f"{col}_missing"] = std_pit[f"{col}_missing"]
        return raw_pit

    def build_targets(
        self,
        feature_panel: pd.DataFrame,
        df_dsi: Optional[pd.DataFrame] = None,
        history_panel: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Step 3: Construct continuous calendar-aligned forward targets (t+1 -> t+6)."""
        target_builder = ForwardReturnTargetBuilder(
            holding_period=self.config.holding_period,
            execution_lag=self.config.execution_lag,
            ret_col="ret_adj",
            df_dsi=df_dsi,
        )
        if history_panel is None:
            return target_builder.build_target_panel(feature_panel)

        target_hist = target_builder.build_target_panel(history_panel)
        target_col = f"fwd_ret_{self.config.holding_period}d"
        out = feature_panel.copy()
        out[target_col] = target_hist[target_col].reindex(out.index)
        return out

    @staticmethod
    def _align_signals_for_execution(
        preds_df: pd.DataFrame,
        market_panel: pd.DataFrame,
        execution_lag: int,
        market_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Shift signal dates forward by execution_lag trading days and filter active assets."""
        if execution_lag == 0 or preds_df.empty:
            return preds_df

        if len(market_dates) <= execution_lag:
            return preds_df.iloc[0:0].copy()

        date_map = {
            pd.Timestamp(market_dates[i]): pd.Timestamp(market_dates[i + execution_lag])
            for i in range(len(market_dates) - execution_lag)
        }

        lagged = preds_df.reset_index().copy()
        lagged["signal_date"] = pd.to_datetime(lagged["date"])
        lagged["date"] = lagged["signal_date"].map(date_map)
        lagged = lagged.dropna(subset=["date"]).copy()
        if lagged.empty:
            return preds_df.iloc[0:0].copy()

        lagged["date"] = pd.to_datetime(lagged["date"]).astype("datetime64[ns]")
        lagged["permno"] = lagged["permno"].astype("int64")
        lagged = lagged.set_index(["date", "permno"]).sort_index()

        if "ret_adj" in market_panel.columns:
            active_idx = market_panel.index[market_panel["ret_adj"].notna()]
        else:
            active_idx = market_panel.index
        return lagged.loc[lagged.index.intersection(active_idx)].sort_index()

    @staticmethod
    def _extract_realized_series(
        sim_output: dict[str, Any],
        market_dates: pd.DatetimeIndex,
        col: str = "net_return",
    ) -> pd.Series:
        """Map BacktestSimulator position-close step returns onto exact realization dates d_{s+1}."""
        daily_summary = sim_output["daily_summary"]
        executed_w = sim_output["executed_weights"]
        if daily_summary.empty:
            return pd.Series(dtype="float64", name=col)

        date_to_pos = {pd.Timestamp(d): i for i, d in enumerate(market_dates)}
        realized_vals: list[float] = []
        realized_dates: list[pd.Timestamp] = []

        for dt in daily_summary.index:
            ts = pd.Timestamp(dt)
            pos = date_to_pos.get(ts)
            if pos is None:
                continue
            has_open_pos = bool(np.any(executed_w.loc[dt].to_numpy(dtype="float64") != 0.0))
            val = float(daily_summary.loc[dt, col])
            if not np.isfinite(val):
                continue
            if has_open_pos:
                if pos + 1 < len(market_dates):
                    realized_dates.append(pd.Timestamp(market_dates[pos + 1]))
                    realized_vals.append(val)
            else:
                # Terminal cohort exit close: net_return = -exit_fee realized on exit date
                realized_dates.append(ts)
                realized_vals.append(val)

        if not realized_dates:
            return pd.Series(dtype="float64", name=col)

        out = pd.Series(realized_vals, index=pd.DatetimeIndex(realized_dates, name="date"), dtype="float64")
        out = out.groupby(level=0).sum().sort_index()
        out.name = col
        return out

    def _simulate_strategy(
        self,
        preds_df: pd.DataFrame,
        market_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        market_dates: pd.DatetimeIndex,
        mode: str,
        rf_series: Optional[pd.DataFrame],
    ) -> dict[str, Any]:
        """Allocate signals (t -> t+1 close), run 5-cohort simulator, and attribute excess returns."""
        exec_signals = self._align_signals_for_execution(
            preds_df=preds_df,
            market_panel=returns_panel,
            execution_lag=self.config.execution_lag,
            market_dates=market_dates,
        )
        if self.config.skip_entry_on_delisting_day and "is_delisting_day" in returns_panel.columns:
            # A stock cannot be bought at the close of its last trading day.
            dl = returns_panel.index[returns_panel["is_delisting_day"].fillna(False).astype(bool)]
            exec_signals = exec_signals.loc[~exec_signals.index.isin(dl)]
        allocator = QuantilePortfolioAllocator(
            num_quantiles=self.config.num_quantiles,
            mode=mode,
            tie_break=self.config.tie_break,
        )
        weights_panel = allocator.allocate(exec_signals)

        cost_model = TransactionCostModel(
            fee_rate=self.config.fee_rate,
            borrow_rate=self.config.borrow_rate,
            use_market_impact=self.config.use_market_impact,
            impact_coeff=self.config.impact_coeff,
            aum=self.config.aum,
            max_participation=self.config.max_participation,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        simulator = BacktestSimulator(
            cost_model=cost_model,
            n_cohorts=self.config.n_cohorts,
            use_market_impact=self.config.use_market_impact,
            liquidity_mode=self.config.liquidity_mode,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        daily_vol, adv = (None, None)
        if self.config.use_market_impact:
            daily_vol, adv = self._impact_inputs(returns_panel)
        sim_out = simulator.run(
            weights=weights_panel,
            returns=returns_panel,
            daily_volatility=daily_vol,
            adv=adv,
            weight_col="weight",
            return_col="ret_adj",
        )

        # Map position-date summary returns onto realization dates d_{s+1} for rf & CapWeighted alignment
        realized_gross = self._extract_realized_series(sim_out, market_dates, col="gross_return")
        realized_net = self._extract_realized_series(sim_out, market_dates, col="net_return")

        realized_summary = pd.DataFrame(
            {"gross_return": realized_gross, "net_return": realized_net}
        ).dropna()
        for cost_col in ("turnover", "fee_cost", "impact_cost", "borrow_cost", "total_cost"):
            if cost_col in sim_out["daily_summary"].columns and not realized_summary.empty:
                cost_s = self._extract_realized_series(sim_out, market_dates, col=cost_col)
                realized_summary[cost_col] = cost_s.reindex(realized_summary.index).fillna(0.0)

        attr_engine = PerformanceAttribution(
            risk_free_rate=self.config.risk_free_rate_fallback,
            mar=self.config.mar,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        attribution = attr_engine.evaluate(realized_summary, rf_series=rf_series)
        attribution["realized_summary"] = realized_summary

        return {
            "weights": weights_panel,
            "simulation": sim_out,
            "attribution": attribution,
            "realized_net_returns": realized_net,
            "realized_gross_returns": realized_gross,
        }

    @staticmethod
    def _check_inputs(df_dsf: pd.DataFrame, df_dsi: Optional[pd.DataFrame]) -> dict[str, Any]:
        """Basic checks on the raw stock file before anything is computed."""
        per_day = df_dsf.groupby("date").size()
        med = float(per_day.median()) if len(per_day) else 0.0
        thin = per_day[per_day < 0.5 * med]
        if len(thin):
            logger.warning(
                "Input check: %d dates have fewer than half the usual number of stocks (e.g. %s).",
                len(thin), ", ".join(str(pd.Timestamp(d).date()) for d in thin.index[:3]),
            )
        missing_in_dsf: list[str] = []
        if df_dsi is not None and not df_dsi.empty and "date" in df_dsi.columns:
            idx_dates = pd.DatetimeIndex(pd.to_datetime(df_dsi["date"]))
            lo, hi = per_day.index.min(), per_day.index.max()
            gap = idx_dates[(idx_dates >= lo) & (idx_dates <= hi)].difference(pd.DatetimeIndex(per_day.index))
            missing_in_dsf = [str(d.date()) for d in gap]
            if missing_in_dsf:
                logger.warning("Input check: %d index trading days have no stock rows (e.g. %s).",
                               len(missing_in_dsf), ", ".join(missing_in_dsf[:3]))
        return {
            "duplicates_dropped": int(df_dsf.attrs.get("n_duplicates_dropped", 0)),
            "n_rows": int(len(df_dsf)),
            "first_date": str(pd.Timestamp(per_day.index.min()).date()) if len(per_day) else None,
            "last_date": str(pd.Timestamp(per_day.index.max()).date()) if len(per_day) else None,
            "median_stocks_per_day": med,
            "thin_dates": [str(pd.Timestamp(d).date()) for d in thin.index],
            "index_dates_without_stock_rows": missing_in_dsf,
        }

    def _ic_alarm(self, label: str, mean_ic: float, alarms: list[str]) -> None:
        """Warn when a mean daily IC is too high to be real: usually contaminated or misdated data."""
        thr = self.config.ic_alarm_threshold
        if thr is not None and np.isfinite(mean_ic) and abs(mean_ic) > thr:
            msg = (f"{label}: mean daily IC {mean_ic:.3f} exceeds {thr:.2f}. Equity ICs are rarely "
                   "above 0.1; check the input data for future information before trusting this run.")
            logger.warning("DATA ALARM. %s", msg)
            alarms.append(msg)

    @staticmethod
    def _compute_pit_equal_weighted_returns(
        target_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> pd.DataFrame:
        """Equal-weighted universe return: same members and dates as the cap-weighted benchmark."""
        ret = pd.to_numeric(returns_panel["ret_adj"], errors="coerce").astype("float64")
        members = ret.reindex(target_panel.index).dropna()
        out = members.groupby(level="date").mean().to_frame("cap_weighted_return")
        out.index = pd.to_datetime(out.index).astype("datetime64[ns]")
        return out

    @staticmethod
    def _impact_inputs(history_panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Daily return volatility (63 days) and dollar ADV (21 days), both known before the trade.

        Both are lagged one day, so the impact charged on day t uses only data through t-1.
        """
        ret = pd.to_numeric(history_panel["ret_adj"], errors="coerce").astype("float64").unstack("permno").sort_index()
        dollar_vol = (
            pd.to_numeric(history_panel["prc"], errors="coerce").abs()
            * pd.to_numeric(history_panel["vol"], errors="coerce")
        ).astype("float64").unstack("permno").reindex(index=ret.index, columns=ret.columns)
        daily_vol = ret.rolling(63, min_periods=50).std(ddof=1).shift(1)
        adv = dollar_vol.rolling(21, min_periods=15).mean().shift(1)
        return daily_vol, adv

    @staticmethod
    def _compute_pit_cap_weighted_returns(
        target_panel: pd.DataFrame,
        history_panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute PIT Top-500 cap-weighted returns using lagged caps from history_panel."""
        if history_panel is None or history_panel.empty:
            return CapWeightedUniverseBenchmark().compute_returns(target_panel)

        cal_dates = pd.DatetimeIndex(np.sort(history_panel.index.get_level_values("date").unique()))
        permnos = pd.Index(np.sort(history_panel.index.get_level_values("permno").unique()), name="permno")

        prc = pd.to_numeric(history_panel["prc"], errors="coerce").abs().astype("float64")
        shrout = pd.to_numeric(history_panel["shrout"], errors="coerce").astype("float64")
        ret = pd.to_numeric(history_panel["ret_adj"], errors="coerce").astype("float64")
        mkt_cap = (prc * shrout.where(shrout > 0.0) * 1000.0).astype("float64")

        cap_wide = mkt_cap.unstack(level="permno").reindex(index=cal_dates, columns=permnos)
        ret_wide = ret.unstack(level="permno").reindex(index=cal_dates, columns=permnos)

        in_pit = pd.Series(True, index=target_panel.index, dtype="bool")
        pit_wide = (
            in_pit.unstack(level="permno")
            .reindex(index=cal_dates, columns=permnos)
            .fillna(False)
        )

        lag_cap = cap_wide.shift(1)
        valid = pit_wide & lag_cap.notna() & (lag_cap > 0.0) & ret_wide.notna()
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
        return out.dropna(subset=["cap_weighted_return"])

    def _evaluate_regime(
        self,
        regime_name: str,
        regime_dates: pd.DatetimeIndex,
        model_preds: dict[str, pd.DataFrame],
        target_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        market_dates: pd.DatetimeIndex,
        rf_series: Optional[pd.DataFrame],
        factors: Optional[pd.DataFrame] = None,
    ) -> dict[str, Any]:
        """Run all 5 hypotheses, Cap-Weighted benchmark, bootstrap, and BH/BY FDR for one regime."""
        regime_start = pd.Timestamp(regime_dates.min())
        regime_end = pd.Timestamp(regime_dates.max())
        # Cap-weighted benchmark covers return realization dates following regime entry
        if self.config.h5_benchmark == "equal":
            cw_full = self._compute_pit_equal_weighted_returns(target_panel, returns_panel)
        else:
            cw_full = self._compute_pit_cap_weighted_returns(target_panel, returns_panel)
        cw_regime = cw_full.loc[
            (cw_full.index >= regime_start) & (cw_full.index <= market_dates[-1])
        ]

        # Simulate H_1..H_4 (L/S) and LightGBM Long-Only
        strat_outputs: dict[str, dict[str, Any]] = {}
        for key, pred_key, mode in (
            ("H_1", "momentum", "long_short"),
            ("H_2", "heuristic", "long_short"),
            ("H_3", "ridge", "long_short"),
            ("H_4", "lgbm", "long_short"),
            ("lgbm_long_only", "lgbm", "long_only"),
        ):
            strat_outputs[key] = self._simulate_strategy(
                preds_df=model_preds[pred_key],
                market_panel=target_panel,
                returns_panel=returns_panel,
                market_dates=market_dates,
                mode=mode,
                rf_series=rf_series,
            )

        # Standalone Cap-Weighted Universe excess return & Sharpe (rf subtracted once)
        cw_ret_series = cw_regime["cap_weighted_return"].reindex(
            strat_outputs["lgbm_long_only"]["realized_net_returns"].index
        ).dropna()
        cw_attr = PerformanceAttribution(
            risk_free_rate=self.config.risk_free_rate_fallback,
            mar=self.config.mar,
            trading_days_per_year=self.config.trading_days_per_year,
        ).evaluate(
            pd.DataFrame({"gross_return": cw_ret_series, "net_return": cw_ret_series}),
            rf_series=rf_series,
        )

        # H_5: LightGBM Long-Only Top Quintile minus Top-500 Cap-Weighted (NO second rf subtraction)
        h5_spread = MultipleTestingEvaluator.build_h5_active_spread(
            strat_outputs["lgbm_long_only"]["realized_net_returns"],
            cw_ret_series,
        )

        hypothesis_series = {
            "H_1": strat_outputs["H_1"]["realized_net_returns"],
            "H_2": strat_outputs["H_2"]["realized_net_returns"],
            "H_3": strat_outputs["H_3"]["realized_net_returns"],
            "H_4": strat_outputs["H_4"]["realized_net_returns"],
            "H_5": h5_spread,
        }

        # Primary (v2): LightGBM minus Momentum, both long-short and net of costs, two-sided.
        primary_test: Optional[dict[str, Any]] = None
        boot_series = dict(hypothesis_series)
        if self.config.primary_paired_test:
            diff = (hypothesis_series["H_4"] - hypothesis_series["H_1"]).dropna()
            diff.name = "H_6"
            nw = compute_newey_west_hac_se(diff, max_lags=self.config.nw_max_lags,
                                           trading_days_per_year=self.config.trading_days_per_year)
            t = float(nw["t_stat"])
            p2 = float(2.0 * norm.sf(abs(t))) if np.isfinite(t) else float("nan")
            primary_test = {
                "hypothesis": "H_6: mean daily (LightGBM L/S net - Momentum L/S net) = 0, two-sided",
                "n_obs": int(len(diff)),
                "annualized_mean_difference": float(diff.mean() * self.config.trading_days_per_year),
                "t_stat": t,
                "p_value_two_sided": p2,
                "reject_at_5pct": bool(np.isfinite(p2) and p2 < 0.05),
                "correlation_H4_H1": float(hypothesis_series["H_4"].corr(hypothesis_series["H_1"])),
                "daily_difference": diff,
            }
            boot_series["H_6"] = diff

        # Joint Circular Block Bootstrap (on net returns & daily ICs)
        joint_ret_df = pd.DataFrame(boot_series).dropna(how="any")
        eval_engine = WalkForwardModelEngine(target_col=f"fwd_ret_{self.config.holding_period}d")
        ic_summaries: dict[str, dict[str, Any]] = {}
        ic_series_map: dict[str, pd.Series] = {}
        for h_id, pred_key in (
            ("H_1", "momentum"),
            ("H_2", "heuristic"),
            ("H_3", "ridge"),
            ("H_4", "lgbm"),
        ):
            pred_df = model_preds[pred_key]
            if "actual" in pred_df.columns and not pred_df["actual"].isna().all():
                ic_sum = eval_engine.evaluate_ic(pred_df)
                ic_summaries[h_id] = ic_sum
                ic_series_map[h_id] = ic_sum["daily_ic"]
        if "H_4" in ic_series_map:
            ic_series_map["H_5"] = ic_series_map["H_4"]

        ic_df = pd.DataFrame(ic_series_map) if ic_series_map else None
        bootstrap = CircularBlockBootstrap(
            block_length=self.config.bootstrap_block_length,
            n_boot=self.config.bootstrap_n_boot,
            seed=self.config.bootstrap_seed,
            trading_days_per_year=self.config.trading_days_per_year,
        )
        bootstrap_out = bootstrap.run(joint_ret_df, ic_df=ic_df)

        # M = 5 Newey-West HAC (L = 5) + BH & BY FDR
        fdr_table = MultipleTestingEvaluator(
            max_lags=self.config.nw_max_lags,
            fdr_alpha=self.config.fdr_alpha,
            trading_days_per_year=self.config.trading_days_per_year,
        ).evaluate_hypotheses(hypothesis_series, require_exact_five=True)

        alphalens_summary: Optional[dict[str, Any]] = None
        if self.config.run_alphalens:
            try:
                adapter = AlphalensAdapter(
                    periods=self.config.alphalens_periods,
                    quantiles=self.config.num_quantiles,
                    max_loss=1.0,
                    run_alphalens=True,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with redirect_stdout(io.StringIO()):
                        factor_data = adapter.build_factor_data(
                            model_preds["lgbm"], target_panel, price_col="cum_ret_index"
                        )
                        al_metrics = adapter.compute_factor_metrics(factor_data)
                alphalens_summary = {
                    "mean_ic_by_horizon": {
                        str(k): float(v) for k, v in al_metrics["mean_ic"].items()
                    },
                    "n_clean_observations": int(len(factor_data)),
                }
            except Exception as exc:
                logger.warning(
                    "Optional Alphalens evaluation skipped for %s: %s", regime_name, exc, exc_info=True
                )
                alphalens_summary = {"error": f"{type(exc).__name__}: {exc}"}

        alarms: list[str] = []
        for h_id, ic_sum in ic_summaries.items():
            self._ic_alarm(f"{regime_name} {h_id}", float(ic_sum["mean_ic"]), alarms)

        attribution: Optional[dict[str, Any]] = None
        if self.config.factor_attribution:
            if factors is None or factors.empty:
                logger.warning("factor_attribution=True but no factor file (ff_carhart_daily.parquet); skipped.")
                attribution = {"status": "skipped: no factor returns loaded"}
            else:
                rf = None
                if rf_series is not None and not rf_series.empty:
                    rf_df = rf_series.set_index("date") if "date" in rf_series.columns else rf_series
                    rf = rf_df["rf"]
                targets = dict(boot_series)
                targets["lgbm_long_only_excess"] = strat_outputs["lgbm_long_only"]["realized_net_returns"]
                attribution = {}
                for k, ser in targets.items():
                    try:
                        attribution[k] = factor_regression(
                            ser, factors, max_lags=self.config.nw_max_lags,
                            trading_days_per_year=self.config.trading_days_per_year,
                            rf=rf if k == "lgbm_long_only_excess" else None,
                        )
                    except Exception as exc:
                        attribution[k] = {"error": f"{type(exc).__name__}: {exc}"}

        return {
            "regime": regime_name,
            "start_date": str(regime_start.date()),
            "primary_test": primary_test,
            "factor_attribution": attribution,
            "data_alarms": alarms,
            "benchmark_kind": self.config.h5_benchmark,
            "end_date": str(regime_end.date()),
            "strategies": strat_outputs,
            "cap_weighted_benchmark": {
                "returns": cw_ret_series,
                "attribution": cw_attr,
            },
            "hypothesis_series": hypothesis_series,
            "ic_summaries": ic_summaries,
            "bootstrap": bootstrap_out,
            "fdr_table": fdr_table,
            "alphalens": alphalens_summary,
        }

    def serialize_artifacts(
        self,
        output_dir: Path,
        results: dict[str, Any],
    ) -> dict[str, Path]:
        """Persist predictions, weights, FDR/bootstrap tables, and JSON summary."""
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, Path] = {}

        val_res = results["validation"]
        lgbm_val_preds = results["model_predictions"]["validation"]["lgbm"]
        lgbm_val_preds.to_parquet(output_dir / "validation_lgbm_predictions.parquet")
        artifacts["validation_predictions"] = output_dir / "validation_lgbm_predictions.parquet"

        val_res["strategies"]["H_4"]["weights"].to_parquet(
            output_dir / "validation_lgbm_ls_weights.parquet"
        )
        artifacts["validation_weights"] = output_dir / "validation_lgbm_ls_weights.parquet"

        val_res["fdr_table"].to_csv(output_dir / "validation_fdr_results.csv")
        artifacts["validation_fdr"] = output_dir / "validation_fdr_results.csv"

        val_res["bootstrap"]["summary_table"].to_csv(output_dir / "validation_bootstrap_ci.csv")
        artifacts["validation_bootstrap"] = output_dir / "validation_bootstrap_ci.csv"

        if results.get("final_test_executed") and "final_test" in results:
            test_res = results["final_test"]
            test_res["fdr_table"].to_csv(output_dir / "final_test_fdr_results.csv")
            artifacts["final_test_fdr"] = output_dir / "final_test_fdr_results.csv"
            test_res["bootstrap"]["summary_table"].to_csv(output_dir / "final_test_bootstrap_ci.csv")
            artifacts["final_test_bootstrap"] = output_dir / "final_test_bootstrap_ci.csv"

        summary_payload = {
            "config": asdict(self.config),
            "run_final_test": bool(self.config.run_final_test),
            "delisting_unresolved_count": int(len(results["delisting_unresolved_log"])),
            "tuning": {
                "lgbm_best_params": results["tuning"]["lgbm"]["best_params"],
                "lgbm_best_n_estimators": results["tuning"]["lgbm"]["best_n_estimators"],
                "lgbm_dev_mean_ic": results["tuning"]["lgbm"]["best_ic_summary"]["mean_ic"],
                "lgbm_dev_fold_metrics": results["tuning"]["lgbm"]["best_ic_summary"].get("fold_metrics"),
                "lgbm_dev_leaf_diagnostics": results["tuning"]["lgbm"].get("leaf_diagnostics"),
                "lgbm_tuning_results": results["tuning"]["lgbm"].get("tuning_results"),
                "ridge_best_alpha": results["tuning"]["ridge"]["best_alpha"],
                "ridge_dev_mean_ic": results["tuning"]["ridge"]["best_ic_summary"]["mean_ic"],
                "ridge_dev_fold_metrics": results["tuning"]["ridge"]["best_ic_summary"].get("fold_metrics"),
            },
            "run_metadata": {**_run_metadata(), "profile": self.config.profile},
            "input_checks": results.get("input_checks"),
            "data_alarms": results.get("data_alarms"),
            "validation": {
                "start_date": val_res["start_date"],
                "end_date": val_res["end_date"],
                "fdr_table": val_res["fdr_table"],
                "bootstrap": val_res["bootstrap"]["summary_table"],
                **self._regime_detail(val_res),
            },
            "final_test": (
                {
                    "status": "UNLOCKED",
                    "start_date": results["final_test"]["start_date"],
                    "end_date": results["final_test"]["end_date"],
                    "fdr_table": results["final_test"]["fdr_table"],
                    "bootstrap": results["final_test"]["bootstrap"]["summary_table"],
                    **self._regime_detail(results["final_test"]),
                }
                if results.get("final_test_executed")
                else {"status": "LOCKED (run_final_test=False)"}
            ),
        }

        metrics_path = output_dir / "metrics_summary.json"
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(_to_json_safe(summary_payload), f, indent=2, allow_nan=False)
        artifacts["metrics_summary"] = metrics_path

        return artifacts

    @staticmethod
    def _write_tuning_checkpoint(out_dir: Path, lgb_out: dict[str, Any], ridge_out: dict[str, Any]) -> None:
        """Save tuning results as soon as they exist, so a later failure does not lose them."""
        ck = out_dir / "checkpoint"
        ck.mkdir(parents=True, exist_ok=True)
        lgb_out["tuning_results"].to_csv(ck / "lgbm_tuning_results.csv", index=False)
        payload = {
            "lgbm_best_params": lgb_out["best_params"],
            "lgbm_best_n_estimators": lgb_out["best_n_estimators"],
            "lgbm_dev_mean_ic": lgb_out["best_ic_summary"]["mean_ic"],
            "ridge": {k: v for k, v in ridge_out.items() if k in ("best_alpha", "best_ic_summary")},
            "run_metadata": _run_metadata(),
        }
        tmp = ck / "tuning.json.tmp"
        tmp.write_text(json.dumps(_to_json_safe(payload), indent=2, allow_nan=True))
        tmp.replace(ck / "tuning.json")

    @staticmethod
    def _regime_detail(res: dict[str, Any]) -> dict[str, Any]:
        """IC, net attribution (incl. drawdown, turnover, cost) and benchmark for one regime."""
        return {
            "ic_summaries": {
                k: {m: v[m] for m in ("mean_ic", "std_ic", "icir", "positive_ic_ratio", "n_valid_dates")}
                for k, v in res["ic_summaries"].items()
            },
            "cap_weighted_net": res["cap_weighted_benchmark"]["attribution"]["net"],
            "strategy_net": {k: v["attribution"]["net"] for k, v in res["strategies"].items()},
            "strategy_cost_decomposition": {
                k: v["attribution"]["cost_decomposition"] for k, v in res["strategies"].items()
            },
            "hypothesis_daily_returns": res.get("hypothesis_series"),
            "daily_ic": {k: v.get("daily_ic") for k, v in res["ic_summaries"].items()},
            "benchmark_kind": res.get("benchmark_kind"),
            "primary_test": (
                {k: v for k, v in res["primary_test"].items() if k != "daily_difference"}
                if res.get("primary_test") else None
            ),
            "factor_attribution": res.get("factor_attribution"),
            "data_alarms": res.get("data_alarms"),
        }

    def format_tear_sheet(self, results: dict[str, Any]) -> str:
        """Render an ASCII summary report covering tuning, quarantined val, and FDR."""
        val_res = results["validation"]
        fdr_df = val_res["fdr_table"]
        width = 82
        border = "=" * width
        divider = "-" * width

        lines = [
            border,
            "PHASE 3.5 CROSS-SECTIONAL EQUITY ALPHA - AUDIT TEAR SHEET".center(width),
            border,
            f"  Dev Tuning        : {self.config.dev_start} to {self.config.dev_end} (4 folds: 2018-2021)",
            f"  Quarantined Val   : {val_res['start_date']} to {val_res['end_date']}",
            f"  Final Test        : {self.config.test_start} to {self.config.test_end} "
            f"{'UNLOCKED' if results.get('final_test_executed') else 'LOCKED (default)'} | profile {self.config.profile}",
            f"  Portfolio Setup   : q={self.config.num_quantiles} | {self.config.n_cohorts} Cohorts | "
            f"Fee={self.config.fee_rate * 1e4:.1f}bps | Borrow={self.config.borrow_rate * 1e4:.0f}bps | "
            f"Impact={'ON' if self.config.use_market_impact else 'OFF'}",
            divider,
            "  1. DEVELOPMENT TUNING (2018-2021 OOS SPEARMAN IC)",
            divider,
            f"  LightGBM Best     : {results['tuning']['lgbm']['best_params']} | "
            f"trees={results['tuning']['lgbm']['best_n_estimators']} | "
            f"mean_IC={results['tuning']['lgbm']['best_ic_summary']['mean_ic']:.4f}",
            f"  Ridge Best        : alpha={results['tuning']['ridge']['best_alpha']} | "
            f"mean_IC={results['tuning']['ridge']['best_ic_summary']['mean_ic']:.4f}",
            divider,
            "  2. QUARANTINED VALIDATION (M = 5 ONE-SIDED HAC L=5 + BH/BY FDR)",
            divider,
            f"  {'Hyp':<5} {'AnnMean':>10} {'HAC_t':>8} {'p_nom':>9} {'BH_p':>9} {'BY_p':>9} {'BH_Rej':>7}",
        ]
        for h_id, row in fdr_df.iterrows():
            lines.append(
                f"  {h_id:<5} {row['annualized_mean'] * 100:>9.2f}% {row['t_stat']:>8.3f} "
                f"{row['p_value']:>9.4f} {row['bh_adj_p']:>9.4f} {row['by_adj_p']:>9.4f} "
                f"{str(bool(row['bh_reject'])):>7}"
            )
        lines += self._primary_lines(val_res, divider)
        if results.get("final_test_executed") and "final_test" in results:
            test_res = results["final_test"]
            lines += [
                divider,
                f"  3. HELD-OUT FINAL TEST {test_res['start_date']} to {test_res['end_date']}",
                divider,
                f"  {'Hyp':<5} {'AnnMean':>10} {'HAC_t':>8} {'p_nom':>9} {'BH_p':>9} {'BY_p':>9} {'BH_Rej':>7}",
            ]
            for h_id, row in test_res["fdr_table"].iterrows():
                lines.append(
                    f"  {h_id:<5} {row['annualized_mean'] * 100:>9.2f}% {row['t_stat']:>8.3f} "
                    f"{row['p_value']:>9.4f} {row['bh_adj_p']:>9.4f} {row['by_adj_p']:>9.4f} "
                    f"{str(bool(row['bh_reject'])):>7}"
                )
            lines += self._primary_lines(test_res, divider)
        for msg in results.get("data_alarms") or []:
            lines.append(f"  DATA ALARM: {msg}")
        lines.append(border)
        return "\n".join(lines)

    @staticmethod
    def _primary_lines(res: dict[str, Any], divider: str) -> list[str]:
        pt = res.get("primary_test")
        if not pt:
            return []
        return [
            divider,
            "  PRIMARY (v2): H_6 = LightGBM L/S minus Momentum L/S, net, two-sided HAC",
            f"  diff={pt['annualized_mean_difference'] * 100:.2f}%/yr | t={pt['t_stat']:.3f} | "
            f"p={pt['p_value_two_sided']:.4f} | corr(H4,H1)={pt['correlation_H4_H1']:.2f} | n={pt['n_obs']}",
        ]

    def run(
        self,
        raw_data: Optional[Union[pd.DataFrame, dict[str, pd.DataFrame]]] = None,
    ) -> dict[str, Any]:
        """Execute the full Phase 3.5 research pipeline."""
        out_dir = Path(self.config.output_dir)
        if self.config.save_artifacts and not self.config.overwrite and (out_dir / "metrics_summary.json").exists():
            raise FileExistsError(
                f"{out_dir} already holds results (metrics_summary.json). Choose a new output folder, "
                "or pass overwrite=True (CLI: --overwrite) to replace them."
            )
        logger.info("[Step 1/7] Ingesting CRSP/FF tables, delisting adjustments, and PIT Top-500...")
        ingested = self.ingest_and_adjust(raw_data=raw_data)
        market_panel = ingested["market_panel"]
        history_panel = ingested["history_panel"]
        df_dsi = ingested["dsi"]
        df_ff = ingested["ff_factors"]

        logger.info("[Step 2/7] Engineering exact 5-factor panel with pre-PIT warm-up, MAD & Z-scoring...")
        feature_panel = self.engineer_features(
            market_panel, df_dsi=df_dsi, history_panel=history_panel
        )

        logger.info("[Step 3/7] Building continuous calendar-aligned forward targets (t+1 -> t+6)...")
        target_panel = self.build_targets(
            feature_panel, df_dsi=df_dsi, history_panel=history_panel
        )

        if df_dsi is not None and not df_dsi.empty and "date" in df_dsi.columns:
            market_dates = pd.DatetimeIndex(
                np.sort(
                    np.union1d(
                        pd.to_datetime(df_dsi["date"].dropna().unique()).to_numpy(),
                        pd.to_datetime(history_panel.index.get_level_values("date").unique()).to_numpy(),
                    )
                )
            )
        else:
            market_dates = pd.DatetimeIndex(
                np.sort(history_panel.index.get_level_values("date").unique())
            )

        splitter = ResearchScheduleSplitter(
            dev_start=self.config.dev_start,
            dev_end=self.config.dev_end,
            dev_val_years=self.config.dev_val_years,
            val_start=self.config.val_start,
            val_end=self.config.val_end,
            test_start=self.config.test_start,
            test_end=self.config.test_end,
            purge_days=self.config.purge_days,
            calendar_dates=market_dates,
            label_span=(
                self.config.execution_lag + self.config.holding_period
                if self.config.trim_period_end
                else 0
            ),
        )

        target_col = f"fwd_ret_{self.config.holding_period}d"
        logger.info("[Step 4/7] Tuning LightGBM and Ridge on 2015-2021 dev folds (2018-2021)...")
        lgb_tuner = ConstrainedLightGBMTuner(
            depth_leaves_grid=self.config.lgb_depth_leaves_grid,
            min_child_samples_grid=self.config.lgb_min_child_samples_grid,
            learning_rate_grid=self.config.lgb_learning_rate_grid,
            n_estimators=self.config.lgb_n_estimators,
            early_stopping_rounds=self.config.lgb_early_stopping_rounds,
            early_stopping_holdout_days=self.config.early_stopping_holdout_days,
            target_col=target_col,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        lgb_tune_out = lgb_tuner.tune(target_panel, splitter=splitter)

        ridge_tuner = RidgeTuner(
            alphas=self.config.ridge_alphas,
            target_col=target_col,
        )
        ridge_tune_out = ridge_tuner.tune(target_panel, splitter=splitter)
        run_alarms: list[str] = []
        self._ic_alarm("development LightGBM", float(lgb_tune_out["best_ic_summary"]["mean_ic"]), run_alarms)
        if self.config.save_artifacts:
            self._write_tuning_checkpoint(out_dir, lgb_tune_out, ridge_tune_out)

        mom_bench = StandaloneMomentumBenchmark(target_col=target_col)
        heur_bench = AlignedFiveFactorHeuristic(target_col=target_col)

        # Quarantined Validation (2022-2023)
        logger.info("[Step 5/7] Evaluating frozen models & benchmarks on quarantined 2022-2023 validation...")
        v_train_idx, v_val_idx = splitter.get_quarantined_val_split(target_panel)
        val_slice = target_panel.iloc[v_val_idx]
        val_dates = pd.DatetimeIndex(np.sort(val_slice.index.get_level_values("date").unique()))

        lgb_val = lgb_tuner.fit_frozen_and_predict(target_panel, v_train_idx, v_val_idx)
        ridge_val = ridge_tuner.fit_frozen_and_predict(target_panel, v_train_idx, v_val_idx)
        mom_val = mom_bench.predict(val_slice)
        heur_val = heur_bench.predict(val_slice)

        val_model_preds = {
            "momentum": mom_val,
            "heuristic": heur_val,
            "ridge": ridge_val["predictions"],
            "lgbm": lgb_val["predictions"],
        }
        val_results = self._evaluate_regime(
            regime_name="validation",
            regime_dates=val_dates,
            model_preds=val_model_preds,
            target_panel=target_panel,
            returns_panel=history_panel,
            market_dates=market_dates,
            rf_series=df_ff,
            factors=ingested.get("factors"),
        )

        results: dict[str, Any] = {
            "config": self.config,
            "market_panel": market_panel,
            "feature_panel": feature_panel,
            "target_panel": target_panel,
            "delisting_unresolved_log": ingested["delisting_unresolved_log"],
            "input_checks": ingested.get("input_checks"),
            "data_alarms": run_alarms,
            "tuning": {
                "lgbm": lgb_tune_out,
                "ridge": ridge_tune_out,
            },
            "model_predictions": {
                "validation": val_model_preds,
            },
            "validation": val_results,
            "final_test_executed": False,
        }

        # Held-Out Final Test (2024-01-02 to 2024-12-20) - strictly gated by run_final_test
        if self.config.run_final_test:
            logger.info("[Step 6/7] UNLOCKED: Evaluating frozen models on 2024 final test set...")
            t_train_idx, t_test_idx = splitter.get_final_test_split(target_panel)
            test_slice = target_panel.iloc[t_test_idx]
            test_dates = pd.DatetimeIndex(
                np.sort(test_slice.index.get_level_values("date").unique())
            )
            lgb_test = lgb_tuner.fit_frozen_and_predict(target_panel, t_train_idx, t_test_idx)
            ridge_test = ridge_tuner.fit_frozen_and_predict(target_panel, t_train_idx, t_test_idx)
            mom_test = mom_bench.predict(test_slice)
            heur_test = heur_bench.predict(test_slice)

            test_model_preds = {
                "momentum": mom_test,
                "heuristic": heur_test,
                "ridge": ridge_test["predictions"],
                "lgbm": lgb_test["predictions"],
            }
            results["model_predictions"]["final_test"] = test_model_preds
            results["final_test"] = self._evaluate_regime(
                regime_name="final_test",
                regime_dates=test_dates,
                model_preds=test_model_preds,
                target_panel=target_panel,
                returns_panel=history_panel,
                market_dates=market_dates,
                rf_series=df_ff,
                factors=ingested.get("factors"),
            )
            results["final_test_executed"] = True
        else:
            logger.info("[Step 6/7] 2024 Final Test is LOCKED (run_final_test=False).")

        artifacts: dict[str, Path] = {}
        for reg in ("validation", "final_test"):
            if reg in results:
                results["data_alarms"] = results["data_alarms"] + list(results[reg].get("data_alarms") or [])
        if self.config.save_artifacts:
            logger.info("[Step 7/7] Serializing Phase 3.5 artifacts to %s...", self.config.output_dir)
            artifacts = self.serialize_artifacts(Path(self.config.output_dir), results)
        results["artifacts"] = artifacts

        tear_sheet = self.format_tear_sheet(results)
        results["tear_sheet"] = tear_sheet
        if self.config.print_report:
            print(tear_sheet)

        return results


CrossSectionalAlphaPipeline = SystematicTradingPipeline
