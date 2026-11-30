# Systematic Cross-Sectional Equity Alpha & Statistical Inference Engine (Phase 3.5)

## 1. Overview & Research Question

This repository implements an institutional-grade quantitative equity research pipeline built to test a single, pre-registered empirical hypothesis:

> **Research Question:** Do constrained non-linear machine learning models (regularized **LightGBM**) and penalized linear models (**Ridge Regression**) improve out-of-sample cross-sectional equity return prediction and risk-adjusted portfolio performance over transparent factor baselines (**Standalone 12–1 Momentum** and an **Aligned 5-Factor Heuristic**) on a **Point-in-Time CRSP Top-500 US Common-Equity Universe** (`2014–2024`)?

To eliminate data snooping, lookahead bias, and backtest overfitting, the codebase enforces a frozen **Phase 3.5** research specification: a strict 6-trading-day calendar purge, quarantined out-of-sample validation (`2022–2023`), a hard-locked final test set (`2024`, disabled by default), 5 overlapping unrebalanced cohorts, and multiple-testing-adjusted statistical inference (`M = 5` pre-specified hypotheses).

> **Empirical Status:** Completed end-to-end on real WRDS CRSP/Fama-French data (`2014–2024`, `delisting_unresolved_count = 117`). Under strict `t+1 -> t+6` 5-cohort execution and `M = 5` BH/BY FDR adjustment (`q = 0.05`), **none of the five hypotheses reject the null** in either `2022–2023` or `2024`, and regularized ML models (`LightGBM`, `Ridge`) do not beat transparent factor baselines (`12–1 Momentum`, `5-Factor Heuristic`) or the `Top-500 Cap-Weighted` benchmark. The original 5-stock academic prototype remains quarantined in [`legacy/`](legacy/) as a frozen historical baseline.

---

## 2. Architecture & Repository Structure

```text
.
├── main.py                      # CLI runner (2024 test locked by default via --run-final-test)
├── requirements.txt             # Pinned Python dependencies
├── src/
│   ├── pipeline.py              # End-to-end Phase 3.5 orchestrator (SystematicTradingPipeline)
│   ├── data/
│   │   ├── wrds_fetcher.py      # WRDS Legacy SIZ extractor (dsf, dsedelist, stocknames, dsi, ff_factors)
│   │   ├── universe.py          # Point-in-Time CRSP Top-500 universe engine (PointInTimeUniverse)
│   │   └── delisting.py         # Strict Shumway delisting engine & UNRESOLVED audit log
│   ├── features/
│   │   └── engine.py            # Calendar-aligned 5-factor engine, MAD winsorization & z=0 imputation
│   ├── validation/
│   │   ├── target.py            # Continuous t+1 -> t+6 compounded targets & delisting cash settlement
│   │   └── splitters.py         # PurgedWalkForwardCV (6-day purge) & ResearchScheduleSplitter
│   ├── models/
│   │   ├── walk_forward.py      # ConstrainedLightGBMTuner, RidgeTuner & leaf concentration diagnostics
│   │   └── benchmarks.py        # 12-1 Momentum, 5-Factor Heuristic & Top-500 Cap-Weighted benchmark
│   ├── portfolio/
│   │   ├── allocator.py         # Option B (+50% L / -50% S) & Long-Only Top Quintile allocator
│   │   └── simulator.py         # 5-overlapping-cohort simulator & gated impact (use_market_impact=False)
│   └── evaluation/
│       ├── metrics.py           # Daily ff.factors_daily.rf excess returns, drawdowns & cost attribution
│       ├── bootstrap.py         # Joint Circular Block Bootstrap (b=5, M=10,000, seed=42)
│       ├── fdr.py               # M=5 one-sided Newey-West HAC (L=5) + BH & BY FDR adjustments
│       └── alphalens_adapter.py # Optional Alphalens adapter (run_alphalens=False by default)
├── tests/                       # 56 unit & integration tests across all 8 test modules
└── legacy/                      # Quarantined 5-stock academic baseline (untouched)
```

---

## 3. Methodology Summary (Phase 3.5)

### 3.1 Data & Point-in-Time CRSP Top-500 Universe (`src/data/`)
- **WRDS Legacy SIZ Tables (`2014-01-01` to `2024-12-31`):** `crsp.dsf`, `crsp.dsedelist`, `crsp.stocknames`, `crsp.dsi.vwretd`, and `ff.factors_daily.rf`.
- **Reconstitution Schedule:** Annual reconstitution on the final trading day of December ($T$), effective on the first trading day of January ($Y+1$).
- **Pre-Ranking Eligibility Filters:**
  1. US common equity share codes: `shrcd` $\in \{10, 11\}$
  2. Effective-dated primary exchange: `exchcd` $\in \{1, 2, 3\}$ with $\text{namedt} \le T \le \text{nameenddt}$
  3. Operating entity exclusions: `siccd` $\neq 6798$ (REITs) and `siccd` $\notin [6720, 6726]$ (closed-end funds)
  4. Minimum closing price hurdle: $|P_T| \ge 5.00$ USD and positive shares outstanding ($S_T > 0$)
  5. Trailing return seasoning: at least 252 valid daily returns in the prior 252 market trading days
- **Selection & Contraction:** Eligible issues are ranked descending by $\text{Cap}_{i,T} = |P_{i,T}| \cdot S_{i,T} \cdot 1000$ with deterministic tie-breaking by `permno` ascending. Mid-year delistings naturally contract daily active membership to $500 - K_t$ without replacement. Missing PIT metadata raises an explicit `ValueError` (silent fallback disabled).

### 3.2 Delisting Engine (`src/data/delisting.py`)
- **Total Return Compounding:** On delisting date `dlstdt`:
  $$R_{i,\text{total}} = (1 + R_{i,\text{ret}})(1 + R_{i,\text{dlret}}) - 1$$
- **Missing `DLRET` Policy:** Exchange-sensitive Shumway imputation (-30% for NYSE/AMEX `exchcd` $\in \{1, 2\}$, -55% for NASDAQ `exchcd` $= 3$) is applied **strictly** to `dlstcd` $\in \{500, 520, 551\text{--}574, 580, 584\}$.
- **Audit Log & Sensitivity Toggles:** Missing `DLRET` on all other codes (including mergers 200–299 and non-listed 500-series codes) is flagged `UNRESOLVED` in `get_unresolved_audit_log()` (setting numeric `dlret = 0.0` in baseline so compounding does not propagate `NaN`s), alongside -100% pessimistic and 0% optimistic sensitivity modes.

### 3.3 Exact 5-Factor Features & Preprocessing (`src/features/engine.py`)
Computed at date $t$ close on the canonical market trading calendar:

| Feature | Definition | Calendar Window | Minimum Valid Obs |
|:---|:---|:---|:---:|
| `mom_12_1` | Compounded total return | $[t-251, t-21]$ | $K \ge 200$ |
| `rev_1m` | Compounded short-term return | $[t-20, t]$ | $K \ge 18$ |
| `vol_63d` | Annualized sample std ($\sqrt{252}\,\hat{\sigma}$) | $[t-62, t]$ | $K \ge 50$ |
| `beta_252d` | Rolling OLS slope vs. `crsp.dsi.vwretd` | $[t-251, t]$ | $K \ge 200$ paired |
| `turnover_21d` | Mean of $\text{vol} / (\text{shrout} \times 1000)$ | $[t-20, t]$ | $K \ge 18$ |

- **MAD Winsorization & Standardization:** Each date $t$, raw features are clipped cross-sectionally to $\text{median}_t \pm 5 \times 1.4826 \times \text{MAD}_t$ (falling back to 1% / 99% quantiles strictly if $\text{MAD}_t = 0$), then cross-sectionally z-scored.
- **Imputation:** Missing feature values are imputed to cross-sectional median ($z = 0.0$) accompanied by binary `*_missing` indicator columns.

### 3.4 Continuous Targets, 6-Day Purge & Regime Schedule (`src/validation/`)
- **Non-Anticipatory Continuous Target:** Signal at close $t$ → enter at close $t+1$ → exit at close $t+6$:
  $$y_{i,t} = \prod_{j=2}^{6}(1 + R_{i,t+j}) - 1$$
  Regression models train directly on continuous $y_{i,t}$ (no quantile discretization). Securities must be active at $t+1$ close; mid-horizon delistings on $t+2$ to $t+6$ realize $R_{\text{total}}$ on `dlstdt` and hold 0% cash through $t+6$.
- **Strict 6-Trading-Day Purge:** `PurgedWalkForwardCV` and `ResearchScheduleSplitter` enforce:
  $$t_{\text{train}} \le T_{\text{val}} - 7$$
  excluding $T_{\text{val}} - 6$ through $T_{\text{val}} - 1$ on the market trading calendar.
- **Frozen Schedule:**
  - **Development / Tuning (`2015-01-01` to `2021-12-31`):** 4 expanding folds validating `2018`, `2019`, `2020`, and `2021`.
  - **Quarantined Validation (`2022-01-01` to `2023-12-31`):** Frozen-model evaluation.
  - **Untouched Final Test (`2024-01-02` to `2024-12-20`):** Terminal signal date `2024-12-20` (allowing 6 trading days through `2024-12-31`), locked by default (`run_final_test = False`).

### 3.5 Models, Benchmarks & 5-Cohort Portfolio Simulation (`src/models/`, `src/portfolio/`)
- **Model & Benchmark Suite:**
  - **Constrained LightGBM:** Grid over `max_depth` $\in \{2, 3, 4\}$, `num_leaves` $\le 2^{\text{depth}}$ (`2:{3,4}`, `3:{4,6,7,8}`, `4:{7,10,14}`), `min_child_samples` $\in \{250, 500, 1000\}$, `learning_rate` $\in \{0.01, 0.03, 0.05\}$, with `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, validation L2 early stopping (`50` rounds), mean OOS daily Spearman IC selection, and leaf concentration diagnostics (unique `permno` counts and max single-stock share per leaf).
  - **Ridge Regression:** Tuned over $\alpha \in \{0.01, 0.1, 1, 10, 100, 1000\}$ on the 4 dev folds by mean OOS daily Spearman IC.
  - **Benchmarks:** Standalone 12–1 Momentum, Aligned 5-Factor Heuristic ($z(\text{mom}_{\text{12-1}}) - z(\text{rev}_{\text{1m}}) - z(\text{vol}_{\text{63d}}) - z(\text{beta}_{\text{252d}}) - z(\text{turnover}_{\text{21d}})$), and Top-500 Cap-Weighted Universe ($t-1$ cap weights).
- **Portfolio Construction & 5 Overlapping Cohorts:**
  - **Quintiles:** $q = 5$ primary ($q = 10$ sensitivity).
  - **Option B (100% Gross Exposure):** +50% Long (top quintile, equal-weighted) / -50% Short (bottom quintile, equal-weighted), $\text{NAV} = 1.0$, daily spread $0.5\,(R_L - R_S)$. Long-Only Top Quintile (+100% Long / 0% Short, 0 bps borrow drag) is constructed for $H_5$.
  - **5 Overlapping Cohorts:** Each day, 20% of capital enters a new cohort at $t+1$ close, drifts unrebalanced across $t+2$ to $t+6$, and exits at $t+6$ close; mid-horizon delistings settle at $R_{\text{total}}$ into 0% cash until maturity.
  - **Costs:** Linear transaction cost $\text{Cost}_t = 2c \cdot \text{Turnover}_t$ ($c = 5$ bps baseline; 10, 15 bps sensitivity) plus short borrow drag $0.5\,(b / 252)$ ($b = 50$ bps annualized baseline; 100, 300 bps sensitivity; 0 for Long-Only). Almgren-Chriss market impact and ADV guards are strictly optional (`use_market_impact = False` by default).

### 3.6 Statistical Inference (`src/evaluation/`)
- **Excess Returns:** Daily `ff.factors_daily.rf` subtraction ($R_t - r_{f,t}$) for standalone portfolio excess returns and excess Sharpe (without double-subtracting $r_f$ from active spread $H_5$).
- **Circular Block Bootstrap:** Joint date-level multi-strategy vector resampling with circular wrapping ($z_{T+j} = z_j$), block length $b = 5$ primary ($b \in \{10, 21\}$ sensitivity), $M = 10{,}000$ replications, `seed = 42`, outputting 95% and 99% percentile CIs for mean daily return, annualized Sharpe, and mean daily Spearman IC.
- **Multiple-Testing Correction ($M = 5$):** Pre-specified one-sided upper-tail hypotheses ($H_0: \mu \le 0$ vs. $H_A: \mu > 0$) evaluated via Newey-West HAC standard errors ($L = 5$, $p_m = 1 - \Phi(t_m)$), **Benjamini-Hochberg FDR** ($q = 0.05$) primary adjusted p-values, and **Benjamini-Yekutieli** sensitivity:
  1. $H_1$: Standalone 12–1 Momentum L/S spread $> 0$
  2. $H_2$: Aligned 5-Factor Heuristic L/S spread $> 0$
  3. $H_3$: Ridge L/S spread $> 0$
  4. $H_4$: LightGBM L/S spread $> 0$
  5. $H_5$: LightGBM Long-Only Top Quintile minus Top-500 Cap-Weighted Universe $> 0$

---

## 4. Empirical Results (2015–2024 WRDS CRSP Top-500)

All empirical runs use the frozen Phase 3.5 specification (`q = 5`, 5 overlapping cohorts, `c = 5 bps` linear fee, `50 bps` annualized short borrow drag, `use_market_impact = False`, daily `ff.factors_daily.rf` excess return subtraction).

### 4.1 2015–2021 Development Tuning (4 Expanding Folds: 2018–2021)
- **Regularized LightGBM (`n_estimators = 12`):** Selected `max_depth = 2`, `num_leaves = 4`, `min_child_samples = 250`, `learning_rate = 0.05`, `subsample = 0.8`, `colsample_bytree = 0.8` with mean OOS daily Spearman IC = **`0.0094`** (`0.0090`, `0.0317`, `-0.0040`, `0.0010` across folds 1–4).
- **Ridge Regression (`alpha = 100.0`):** Mean OOS daily Spearman IC = **`0.0057`** (`-0.0193`, `0.0296`, `0.0016`, `0.0107` across folds 1–4).

### 4.2 2022–2023 Quarantined Validation (`2022-01-03` to `2023-12-29`, `505` trading days)

| Strategy / Benchmark | Mean IC | ICIR | Net Ann. Return | Excess Sharpe | Max DD | Turnover | BH Adj. p (Reject) |
|:---|---:|---:|---:|---:|---:|---:|:---|
| `H_1` (12–1 Momentum L/S) | `0.0183` | `0.0754` | `2.19%` | `-0.0821` | `14.53%` | `7.49x` | `0.6051` (`False`) |
| `H_2` (5-Factor Heuristic L/S) | `0.0151` | `0.0473` | `2.69%` | `-0.0316` | `16.52%` | `9.04x` | `0.6051` (`False`) |
| `H_3` (Ridge L/S) | `-0.0043` | `-0.0143` | `-1.23%` | `-0.2785` | `19.31%` | `10.62x` | `0.6051` (`False`) |
| `H_4` (LightGBM L/S) | `-0.0076` | `-0.0282` | `-2.61%` | `-0.3779` | `19.63%` | `13.30x` | `0.6051` (`False`) |
| `lgbm_long_only` (Top Quintile) | `-0.0076` | `-0.0282` | `-0.32%` | `-0.0922` | `40.17%` | `9.43x` | `0.6051` (`False`, `H_5 = -3.43%`) |
| `Top-500 Cap-Weighted` | — | — | `3.11%` | `-0.0043` | `25.01%` | — | — |

### 4.3 2024 Untouched Final Test (`2024-01-02` to `2024-12-20`, `250` trading days)

| Strategy / Benchmark | Mean IC | ICIR | Net Ann. Return | Spread Sharpe | Excess Sharpe | Max DD | Turnover | Cost Drag | BH Adj. p (Reject) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `H_1` (12–1 Momentum L/S) | `0.0471` | `0.2487` | `11.41%` | `1.4671` | `0.8190` | `4.31%` | `7.29x` | `97.5 bps` | `0.2553` (`False`) |
| `H_2` (5-Factor Heuristic L/S) | `0.0160` | `0.0818` | `-0.90%` | `-0.1070` | `-0.7083` | `8.47%` | `9.66x` | `121.2 bps` | `0.6261` (`False`) |
| `H_3` (Ridge L/S) | `0.0109` | `0.0561` | `-0.65%` | `-0.0839` | `-0.7317` | `8.25%` | `13.49x` | `159.5 bps` | `0.6261` (`False`) |
| `H_4` (LightGBM L/S) | `0.0098` | `0.0536` | `2.94%` | `0.3950` | `-0.2815` | `6.75%` | `16.34x` | `187.1 bps` | `0.6261` (`False`) |
| `lgbm_long_only` (Top Quintile) | `0.0098` | `0.0536` | `22.51%` | `1.1241` | `0.8724` | `13.43%` | `13.29x` | `132.9 bps` | `0.6261` (`False`, `H_5 = -3.48%`) |
| `Top-500 Cap-Weighted` | — | — | `26.00%` | `1.9925` | `1.6062` | `8.90%` | — | — | — |

**Key Empirical Finding:** This is a transparent **null and benchmark-outperformance finding**. Among the top 500 most liquid US equities using strictly 5 trailing price/volume/beta features and realistic `t+1 -> t+6` 5-cohort execution costs, higher-turnover ML signals (`13.30x–16.34x` annualized L/S turnover for LightGBM vs. `7.29x–7.49x` for Momentum) did not extract statistically significant net alpha (`0/5` FDR rejections in both `2022–2023` and `2024`), and `LightGBM Long-Only` trailed the `Top-500 Cap-Weighted` benchmark (`-3.43%`/yr in `2022–2023`, `-3.48%`/yr in `2024`). Even in `2024`, where `12–1 Momentum` (`H_1`) reached `11.41%` net spread return with positive 95% bootstrap IC CI (`[0.0040, 0.0845]`), its one-sided HAC test (`t = 1.635`, nominal `p = 0.0511`) did not survive `M = 5` BH (`0.2553`) or BY (`0.5830`) adjustment.

---

## 5. Quickstart, CLI Usage & Verification

### 5.1 Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 5.2 Run the Automated Test Suite
All 56 unit and integration tests across the 8 test modules pass (`56/56`):
```bash
python3 -m unittest discover -s tests -v
```

### 5.3 Run the Pipeline CLI (`main.py`)
By default, `--run-final-test` is `False` so the 2024 test set remains untouched during development and validation:
```bash
# Default: 2015–2021 dev tuning + 2022–2023 quarantined validation (2024 locked)
python main.py --data data/raw --output reports/

# Download fresh WRDS tables (requires WRDS_USERNAME / .pgpass)
export WRDS_USERNAME="your_wrds_username"
python main.py --wrds --output reports/

# Explicitly unlock the untouched 2024 final test set (terminal signal 2024-12-20)
python main.py --data data/raw --output reports/ --run-final-test
```

Key CLI sensitivity flags: `--delisting-sensitivity {shumway,-100%,0%}`, `--quantiles {5,10}`, `--fee-bps {5,10,15}`, `--borrow-bps {50,100,300}`, `--bootstrap-block {5,10,21}`, `--use-market-impact` (default off).

### 5.4 Programmatic Usage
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
