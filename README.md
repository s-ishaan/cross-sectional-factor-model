# Systematic Cross-Sectional Equity Alpha Research Engine (Phase 3.5)

## 1. Overview

This repository implements a disciplined, reproducible cross-sectional equity research pipeline for US common stocks over **2014-01-01 to 2024-12-31** using WRDS Legacy SIZ CRSP and Fama-French daily tables. The architecture enforces point-in-time constituent selection, exchange-sensitive Shumway delisting handling with `UNRESOLVED` audit logging, calendar-aligned 5-factor engineering, continuous forward targets with a strict 6-trading-day purge, constrained gradient-boosted and linear models, 5-overlapping-cohort portfolio simulation, and formal multiple-testing statistical inference.

---

## 2. Frozen Research Specification (Phase 3.5)

### 2.1 Data & Point-in-Time CRSP Top-500 Universe (`src/data/`)
- **WRDS Sources:** `crsp.dsf`, `crsp.dsedelist`, `crsp.stocknames`, `crsp.dsi.vwretd`, `ff.factors_daily.rf` (`2014-01-01` to `2024-12-31`).
- **Universe Definition:** Point-in-Time CRSP Top-500 US Common-Equity Universe with annual reconstitution on the final trading day of December, effective the first trading day of January.
- **Pre-Ranking Eligibility Filters:**
  - Share code `shrcd IN (10, 11)`
  - Effective-dated exchange `exchcd IN (1, 2, 3)` (`namedt <= date <= nameenddt`)
  - Industry exclusions: `siccd != 6798` (REITs) and `siccd NOT BETWEEN 6720 AND 6726` (closed-end funds)
  - Price floor `|prc| >= 5.00`
  - Minimum `252` valid daily returns in the trailing `252` market trading days
- **Ranking & Delistings:** Eligible securities are ranked descending by `|prc| * shrout * 1000` with deterministic tie-breaking on `permno` ascending. Midyear delistings naturally contract active membership to `500 - K_t` without replacement. Missing PIT inputs raise an explicit `ValueError` (no silent fallback).

### 2.2 Delisting Engine (`src/data/delisting.py`)
- Compounds final trading-day return with delisting settlement on `dlstdt`:
  `R_total = (1 + RET) * (1 + DLRET) - 1`.
- **Missing `DLRET` Policy:** Applies exchange-sensitive Shumway distress imputation (`-30%` for NYSE/AMEX `exchcd in {1, 2}`, `-55%` for NASDAQ `exchcd == 3`) strictly to `dlstcd IN {500, 520, 551-574, 580, 584}`.
- **Audit Log & Sensitivity:** Flags all other missing `DLRET` events (including mergers `200-299` and non-list `500`-series codes) as `UNRESOLVED` in an audit log (setting numeric `dlret = 0.0` in baseline so compounding does not propagate `NaN`s), and supports `-100%` pessimistic and `0%` optimistic sensitivity toggles.

### 2.3 Exact 5-Factor Features & Preprocessing (`src/features/engine.py`)
Computed at date `t` close on the canonical market trading calendar:
1. `mom_12_1`: compounded return from `t-251` to `t-21` (min `200` valid days)
2. `rev_1m`: compounded return from `t-20` to `t` (min `18` valid days)
3. `vol_63d`: annualized sample standard deviation over trailing `63` days (`K >= 50`)
4. `beta_252d`: `252`-day rolling OLS slope vs `crsp.dsi.vwretd` (`K >= 200` paired observations)
5. `turnover_21d`: `21`-day mean of `vol / (shrout * 1000)` (min `18` valid days)

Each raw factor undergoes daily cross-sectional **MAD winsorization** (`median +/- 5 * 1.4826 * MAD_t`, falling back to `1%/99%` quantiles strictly when `MAD_t == 0`), cross-sectional Z-scoring, and median imputation (`z = 0.0`) paired with binary `*_missing` indicator columns.

### 2.4 Continuous Targets, 6-Day Purge & Regime Schedule (`src/validation/`)
- **Target:** Signal at close `t` -> enter at close `t+1` -> exit at close `t+6`:
  `y_{i,t} = prod_{j=2..6}(1 + R_{i,t+j}) - 1` (continuous target; no quantile discretization for regression training).
- **Entry & Delisting Settlement:** Securities must be active at `t+1` close; mid-horizon delistings on `t+2..t+6` compound `R_total` on `dlstdt` and hold `0%` cash through `t+6`.
- **Purge & Schedule:** Strict **6-trading-day calendar purge** (`t_train <= T_val - 7`).
  - **Development/Tuning (`2015-01-01` to `2021-12-31`):** 4 expanding folds validating `2018`, `2019`, `2020`, `2021`.
  - **Quarantined Validation (`2022-01-01` to `2023-12-31`):** frozen-model evaluation.
  - **Untouched Final Test (`2024-01-02` to `2024-12-20`):** locked by default (`--run-final-test` required to unlock).

### 2.5 Models & Benchmarks (`src/models/`)
- **Constrained LightGBM Regressor:** Grid over `max_depth` in `{2, 3, 4}`, `num_leaves <= 2^max_depth` (`2:{3,4}`, `3:{4,6,7,8}`, `4:{7,10,14}`), `min_child_samples` in `{250, 500, 1000}`, `learning_rate` in `{0.01, 0.03, 0.05}`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, validation L2 early stopping (`50` rounds), OOS daily Spearman IC selection, and leaf concentration diagnostics.
- **Ridge Regression:** Tuned over `alpha` in `{0.01, 0.1, 1, 10, 100, 1000}`.
- **Benchmarks:** Standalone `12-1` Momentum, Aligned 5-Factor Heuristic (`z(mom_12_1) - z(rev_1m) - z(vol_63d) - z(beta_252d) - z(turnover_21d)`), and Top-500 Cap-Weighted Universe (`t-1` cap weights).

### 2.6 5-Overlapping-Cohort Portfolio Simulation (`src/portfolio/`)
- **Quantiles:** `q = 5` primary (`q = 10` sensitivity).
- **Option B Long-Short:** `+50%` Long (top quintile) / `-50%` Short (bottom quintile), `NAV = 1.0`, spread `0.5 * (R_L - R_S)`.
- **Long-Only Top Quintile:** `+100%` Long / `0%` Short (`0` borrow drag) for `H_5`.
- **5 Overlapping Cohorts:** `20%` of capital enters each day at `t+1` close, drifts unrebalanced across `t+2..t+6`, and exits at `t+6` close; mid-horizon delistings settle at `R_total` into `0%` cash until maturity.
- **Friction:** Linear fee `Cost_t = 2c * Turnover_t` (`c = 5 bps` baseline; `10`/`15 bps` sensitivity) + borrow drag `0.5 * (b / 252)` (`b = 50 bps` annualized baseline; `100`/`300 bps` sensitivity). Almgren-Chriss market impact and ADV guards are strictly optional (`use_market_impact=False` by default).

### 2.7 Statistical Inference (`src/evaluation/`)
- **Excess Returns:** Daily `ff.factors_daily.rf` subtraction for standalone portfolio excess returns and excess Sharpe (without double-subtracting `rf` from active spread `H_5`).
- **Circular Block Bootstrap:** Joint date-level multi-strategy vector resampling (`b = 5` primary; `10`/`21` sensitivity; `M = 10,000`; `seed = 42`), reporting `95%` and `99%` percentile CIs for mean return, annualized Sharpe, and mean IC.
- **Multiple-Testing Correction (`M = 5`):** One-sided upper-tail Newey-West HAC (`L = 5`) t-tests for `H_1..H_5` with **Benjamini-Hochberg FDR** (`q = 0.05`) primary and **Benjamini-Yekutieli** sensitivity.

---

## 3. Repository Layout

- `src/data/`: `wrds_fetcher.py`, `universe.py`, `delisting.py`
- `src/features/`: `engine.py`
- `src/validation/`: `target.py`, `splitters.py`
- `src/models/`: `walk_forward.py`, `benchmarks.py`
- `src/portfolio/`: `allocator.py`, `simulator.py`
- `src/evaluation/`: `metrics.py`, `bootstrap.py`, `fdr.py`, `alphalens_adapter.py`
- `src/pipeline.py`: End-to-end Phase 3.5 orchestrator (`SystematicTradingPipeline`)
- `main.py`: CLI entry point
- `tests/`: Unit and integration test suite
- `legacy/`: Frozen historical baseline (untouched)

---

## 4. Usage & Testing

### 4.1 Run the Test Suite
```bash
python3 -m unittest discover -s tests -v
```

### 4.2 Run the Pipeline CLI
```bash
# Default: 2015-2021 dev tuning + 2022-2023 quarantined validation (2024 locked)
python main.py --data data/raw --output reports/

# Unlock untouched 2024 final test evaluation
python main.py --data data/raw --output reports/ --run-final-test
```

### 4.3 Programmatic API
```python
from src.pipeline import PipelineConfig, SystematicTradingPipeline

config = PipelineConfig(
    data_path="data/raw",
    num_quantiles=5,
    use_market_impact=False,
    run_final_test=False,
    output_dir="reports/",
)
results = SystematicTradingPipeline(config).run()
print(results["validation"]["fdr_table"])
```
