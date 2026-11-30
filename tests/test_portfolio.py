"""
Unit tests for src/portfolio (QuantilePortfolioAllocator, TransactionCostModel, BacktestSimulator).
"""

import unittest
import warnings

import numpy as np
import pandas as pd

from src.portfolio import BacktestSimulator, QuantilePortfolioAllocator, TransactionCostModel
from src.portfolio.allocator import QuantilePortfolioAllocator as DirectAllocator
from src.portfolio.simulator import (
    BacktestSimulator as DirectSimulator,
    TransactionCostModel as DirectCostModel,
)


class TestQuantilePortfolioAllocator(unittest.TestCase):
    """Tests for Phase 3.5 Option B Long-Short (q=5/q=10) and Long-Only allocation."""

    @staticmethod
    def _build_predictions(
        n_dates: int = 5, n_assets: int = 20, seed: int = 123
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2022-01-03", periods=n_dates)
        permnos = [10000 + i for i in range(n_assets)]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        preds = rng.normal(0.0, 1.0, size=len(idx))
        df = pd.DataFrame({"pred": preds}, index=idx)
        df["predicted_rank"] = df.groupby(level="date")["pred"].rank(pct=True)
        return df

    def test_package_export_and_defaults(self) -> None:
        self.assertIs(QuantilePortfolioAllocator, DirectAllocator)
        self.assertIs(TransactionCostModel, DirectCostModel)
        self.assertIs(BacktestSimulator, DirectSimulator)

        alloc = QuantilePortfolioAllocator()
        self.assertEqual(alloc.num_quantiles, 5)
        self.assertEqual(alloc.top_quantile, 4)
        self.assertEqual(alloc.bottom_quantile, 0)
        self.assertEqual(alloc.mode, "long_short")
        self.assertEqual(alloc.gross_leverage, 1.0)

    def test_option_b_quintile_and_decile_sensitivity(self) -> None:
        preds = self._build_predictions(n_dates=5, n_assets=20)

        # Primary q=5 Option B: 4 longs (+0.125 each = +0.50), 4 shorts (-0.125 each = -0.50)
        alloc_q5 = QuantilePortfolioAllocator(num_quantiles=5, mode="long_short")
        w_q5 = alloc_q5.allocate(preds)
        for _, grp in w_q5.groupby(level="date"):
            w = grp["weight"]
            self.assertAlmostEqual(float(w.sum()), 0.0, places=12)
            self.assertAlmostEqual(float(w[w > 0].sum()), 0.5, places=12)
            self.assertAlmostEqual(float(w[w < 0].sum()), -0.5, places=12)
            self.assertAlmostEqual(float(w.abs().sum()), 1.0, places=12)
            self.assertEqual(int((w > 0).sum()), 4)
            self.assertEqual(int((w < 0).sum()), 4)
            self.assertTrue(np.allclose(w[w > 0], 0.125))
            self.assertTrue(np.allclose(w[w < 0], -0.125))

        # Sensitivity q=10 Option B: 2 longs (+0.25 each = +0.50), 2 shorts (-0.25 each = -0.50)
        alloc_q10 = QuantilePortfolioAllocator(num_quantiles=10, mode="long_short")
        w_q10 = alloc_q10.allocate(preds)
        for _, grp in w_q10.groupby(level="date"):
            w = grp["weight"]
            self.assertAlmostEqual(float(w.sum()), 0.0, places=12)
            self.assertAlmostEqual(float(w[w > 0].sum()), 0.5, places=12)
            self.assertAlmostEqual(float(w[w < 0].sum()), -0.5, places=12)
            self.assertEqual(int((w > 0).sum()), 2)
            self.assertEqual(int((w < 0).sum()), 2)

        # Verify flat DataFrame format preservation & allocate_matrix
        flat_out = alloc_q5.allocate(preds.reset_index())
        self.assertFalse(isinstance(flat_out.index, pd.MultiIndex))
        wide = alloc_q5.allocate_matrix(preds)
        self.assertEqual(wide.shape, (5, 20))
        self.assertTrue(np.allclose(wide.sum(axis=1), 0.0))
        self.assertTrue(np.allclose(wide.abs().sum(axis=1), 1.0))

    def test_long_only_top_quintile_allocation(self) -> None:
        preds = self._build_predictions(n_dates=4, n_assets=20)
        alloc_lo = QuantilePortfolioAllocator(num_quantiles=5, mode="long_only")
        allocated = alloc_lo.allocate(preds)

        for _, grp in allocated.groupby(level="date"):
            w = grp["weight"]
            self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
            self.assertAlmostEqual(float(w.abs().sum()), 1.0, places=12)
            self.assertEqual(int((w < 0).sum()), 0)
            self.assertEqual(int((w > 0).sum()), 4)
            self.assertTrue(np.allclose(w[w > 0], 0.25))

    def test_thin_cross_section_and_invalid_params(self) -> None:
        dates = pd.bdate_range("2022-03-01", periods=2)
        permnos = [1, 2, 3, 4]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        preds = pd.DataFrame({"pred": np.arange(8, dtype=float)}, index=idx)

        allocator = QuantilePortfolioAllocator(num_quantiles=5)
        allocated = allocator.allocate(preds)
        self.assertTrue((allocated["weight"] == 0.0).all())
        self.assertTrue(allocated["quantile"].isna().all())

        with self.assertRaises(ValueError):
            QuantilePortfolioAllocator(num_quantiles=1)
        with self.assertRaises(ValueError):
            QuantilePortfolioAllocator(num_quantiles=5, top_quantile=2, bottom_quantile=2)
        with self.assertRaises(ValueError):
            QuantilePortfolioAllocator(mode="invalid_mode")
        with self.assertRaises(ValueError):
            QuantilePortfolioAllocator(weighting_scheme="rank_weighted")


class TestOverlappingCohortBacktestSimulator(unittest.TestCase):
    """Tests for 5 overlapping cohorts, t+1->t+6 drift, delisting cash settlement, and costs."""

    def test_single_cohort_t_plus_1_to_t_plus_6_drift_and_exit(self) -> None:
        # 8 dates: d[0] signal -> enters d[1] close (20% of NAV), drifts d[2..6], exits d[6] close
        dates = pd.bdate_range("2022-04-01", periods=8)
        permnos = [101, 102]
        # Signal at d[0]: +0.5 long 101, -0.5 short 102
        weights = pd.DataFrame([[0.5, -0.5]], index=[dates[0]], columns=permnos)
        returns = pd.DataFrame(
            [
                [0.10, -0.10],  # d[0]: ignored due to execution_lag=1
                [0.20, -0.20],  # d[1]: entry day return (before t+1 close -> ignored)
                [0.05, -0.05],  # d[2] (t+2): cohort earns 0.2*(0.5*0.05 + (-0.5)*(-0.05)) = +0.005
                [0.02, 0.00],   # d[3] (t+3)
                [0.01, -0.01],  # d[4] (t+4)
                [0.03, 0.02],   # d[5] (t+5)
                [-0.02, 0.04],  # d[6] (t+6): exit close after earning d[6] return
                [0.50, -0.50],  # d[7] (t+7): cohort already exited -> 0.0 return!
            ],
            index=dates,
            columns=permnos,
        )

        sim = BacktestSimulator(
            cost_model=TransactionCostModel(fee_rate=0.0, borrow_rate=0.0),
            n_cohorts=5,
        )
        self.assertFalse(sim.use_market_impact)
        out = sim.run(weights=weights, returns=returns, execution_lag=1)
        summary = out["daily_summary"]

        # Simulation starts at d[1] (t+1 close) and runs through d[6] (t+6 exit close)
        self.assertEqual(list(summary.index), list(dates[1:7]))
        # Entry at d[1] close: 20% gross exposure (+0.10, -0.10), 80% cash
        self.assertAlmostEqual(summary.loc[dates[1], "gross_exposure"], 0.20, places=12)
        self.assertAlmostEqual(summary.loc[dates[1], "cash_exposure"], 0.80, places=12)
        self.assertEqual(int(summary.loc[dates[1], "n_active_cohorts"]), 1)
        # Entry turnover = 0.5 * (0.10 + 0.10) = 0.10
        self.assertAlmostEqual(summary.loc[dates[1], "turnover"], 0.10, places=12)
        # First interval return (d[1] -> d[2]): 0.10*(0.05) + (-0.10)*(-0.05) = 0.01
        self.assertAlmostEqual(summary.loc[dates[1], "gross_return"], 0.01, places=12)

        # Intermediate days d[2..5]: unrebalanced => zero turnover
        for d in dates[2:6]:
            self.assertAlmostEqual(summary.loc[d, "turnover"], 0.0, places=12)
            self.assertEqual(int(summary.loc[d, "n_active_cohorts"]), 1)

        # Exit at d[6] close: all holdings liquidated -> executed_weights == 0, gross_return == 0
        self.assertEqual(int(summary.loc[dates[6], "n_active_cohorts"]), 0)
        self.assertAlmostEqual(summary.loc[dates[6], "gross_exposure"], 0.0, places=12)
        self.assertAlmostEqual(summary.loc[dates[6], "gross_return"], 0.0, places=12)
        self.assertGreater(summary.loc[dates[6], "turnover"], 0.0)

    def test_five_overlapping_cohorts_steady_state_exposure_and_turnover(self) -> None:
        dates = pd.bdate_range("2022-05-02", periods=14)
        permnos = [101, 102, 103, 104]
        # Rotate completely between pair (101,102) and pair (103,104) every 5 days
        w_rows = []
        for idx in range(10):
            if (idx // 5) % 2 == 0:
                w_rows.append([0.5, -0.5, 0.0, 0.0])
            else:
                w_rows.append([0.0, 0.0, 0.5, -0.5])
        weights = pd.DataFrame(w_rows, index=dates[:10], columns=permnos)
        # Zero returns to isolate exact steady-state cohort weights & 20% turnover
        returns = pd.DataFrame(0.0, index=dates, columns=permnos)

        c_fee = 5e-4
        b_rate = 0.0050
        sim = BacktestSimulator(
            cost_model=TransactionCostModel(fee_rate=c_fee, borrow_rate=b_rate),
            n_cohorts=5,
        )
        out = sim.run(weights=weights, returns=returns)
        summary = out["daily_summary"]

        # Ramp-up days 0..3: 1, 2, 3, 4 cohorts (gross 0.2, 0.4, 0.6, 0.8)
        for i in range(4):
            self.assertEqual(int(summary.iloc[i]["n_active_cohorts"]), i + 1)
            self.assertAlmostEqual(summary.iloc[i]["gross_exposure"], 0.2 * (i + 1), places=12)

        # Steady state on day 4: 5 cohorts active => 100% gross (+0.5 L / -0.5 S), 0% net
        self.assertEqual(int(summary.iloc[4]["n_active_cohorts"]), 5)
        self.assertAlmostEqual(summary.iloc[4]["gross_exposure"], 1.0, places=12)
        self.assertAlmostEqual(summary.iloc[4]["net_exposure"], 0.0, places=12)
        self.assertAlmostEqual(summary.iloc[4]["borrow_cost"], 0.5 * (b_rate / 252.0), places=12)

        # Day 5 (cohort 0 of (101,102) exits -0.20, new cohort of (103,104) enters +0.20):
        # sum(|dw|) = 0.40 => one-way turnover = 0.20 => fee = 2 * c * 0.20 = 2e-4
        self.assertAlmostEqual(summary.iloc[5]["turnover"], 0.20, places=12)
        self.assertAlmostEqual(summary.iloc[5]["fee_cost"], 2.0 * c_fee * 0.20, places=12)
        self.assertAlmostEqual(summary.iloc[5]["borrow_cost"], 0.5 * (b_rate / 252.0), places=12)
        self.assertAlmostEqual(summary.iloc[5]["impact_cost"], 0.0, places=12)

    def test_mid_horizon_delisting_settles_to_cash_without_early_rebalance(self) -> None:
        dates = pd.bdate_range("2022-06-01", periods=8)
        permnos = [101, 102]
        # Cohort enters at d[0] close: +0.5 on 101, -0.5 on 102 (20% => +0.10, -0.10)
        weights = pd.DataFrame([[0.5, -0.5]], index=[dates[0]], columns=permnos)
        # 101 delists on d[2] with R_total = -0.40; absent on d[3..7]; 102 has 0% return throughout
        rows = []
        for idx, d in enumerate(dates):
            if idx <= 2:
                r101 = -0.40 if idx == 2 else 0.0
                rows.append({"date": d, "permno": 101, "ret_adj": r101, "is_delisting_day": idx == 2})
            rows.append({"date": d, "permno": 102, "ret_adj": 0.0, "is_delisting_day": False})
        returns_panel = pd.DataFrame(rows).set_index(["date", "permno"])

        sim = BacktestSimulator(
            cost_model=TransactionCostModel(fee_rate=0.001, borrow_rate=0.0),
            n_cohorts=5,
        )
        out = sim.run(weights=weights, returns=returns_panel, return_col="ret_adj")
        summary = out["daily_summary"]

        # Over (d[1], d[2]] (booked on d[1]), cohort realizes +0.10 * (-0.40) = -0.04
        self.assertAlmostEqual(summary.loc[dates[1], "gross_return"], -0.04, places=12)

        # At d[2] close: 101 settled into 0% cash (executed_weight[d[2], 101] == 0.0)
        # and ZERO artificial trade turnover is charged on d[2] or d[3]!
        self.assertAlmostEqual(out["executed_weights"].loc[dates[2], 101], 0.0, places=12)
        self.assertAlmostEqual(summary.loc[dates[2], "turnover"], 0.0, places=12)
        self.assertAlmostEqual(summary.loc[dates[2], "fee_cost"], 0.0, places=12)
        self.assertAlmostEqual(summary.loc[dates[3], "turnover"], 0.0, places=12)
        # On d[5] exit close, only short 102 remains to liquidate (0.10 / (1 - 0.04) => turnover 0.5 * |dw|)
        self.assertAlmostEqual(out["trades"].loc[dates[5], 101], 0.0, places=12)
        self.assertLess(out["drifted_weights"].loc[dates[5], 102], 0.0)

    def test_long_only_zero_borrow_and_cost_sensitivity_sweeps(self) -> None:
        dates = pd.bdate_range("2022-07-01", periods=8)
        permnos = [101, 102]
        weights = pd.DataFrame(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
            index=dates[:5],
            columns=permnos,
        )
        returns = pd.DataFrame(0.01, index=dates, columns=permnos)

        # Long-Only: zero short exposure => zero borrow drag even with borrow_rate=300 bps
        sim_lo = BacktestSimulator(
            cost_model=TransactionCostModel(fee_rate=5e-4, borrow_rate=0.0300),
            n_cohorts=5,
        )
        out_lo = sim_lo.run(weights=weights, returns=returns)
        self.assertTrue((out_lo["daily_summary"]["borrow_cost"] == 0.0).all())
        self.assertTrue((out_lo["daily_summary"]["short_exposure"] == 0.0).all())

        # Sensitivity sweeps for Option B L/S: c in {5, 10, 15} bps, b in {50, 100, 300} bps
        ls_weights = pd.DataFrame([[0.5, -0.5]] * 5, index=dates[:5], columns=permnos)
        zero_ret = pd.DataFrame(0.0, index=dates, columns=permnos)
        for c_bps in (5e-4, 10e-4, 15e-4):
            for b_bps in (0.0050, 0.0100, 0.0300):
                sim_s = BacktestSimulator(
                    cost_model=TransactionCostModel(fee_rate=c_bps, borrow_rate=b_bps),
                    n_cohorts=5,
                )
                row4_zero = sim_s.run(weights=ls_weights, returns=zero_ret)["daily_summary"].iloc[4]
                self.assertAlmostEqual(row4_zero["borrow_cost"], 0.5 * (b_bps / 252.0), places=12)
                self.assertAlmostEqual(row4_zero["fee_cost"], 2.0 * c_bps * row4_zero["turnover"], places=12)

                row4_drift = sim_s.run(weights=ls_weights, returns=returns)["daily_summary"].iloc[4]
                self.assertAlmostEqual(
                    row4_drift["borrow_cost"],
                    abs(row4_drift["short_exposure"]) * (b_bps / 252.0),
                    places=12,
                )

    def test_market_impact_and_adv_guards_disabled_by_default(self) -> None:
        dates = pd.bdate_range("2022-08-01", periods=6)
        permnos = [101, 102]
        weights = pd.DataFrame([[0.5, -0.5]], index=[dates[0]], columns=permnos)
        returns = pd.DataFrame(0.0, index=dates, columns=permnos)
        daily_vol = pd.DataFrame(0.05, index=dates, columns=permnos)
        # Tiny ADV ($100k vs $10M trade) would trigger huge impact & violations if enabled
        adv = pd.DataFrame(100_000.0, index=dates, columns=permnos)

        # Default use_market_impact=False: zero impact, zero violations, no warnings
        sim_default = BacktestSimulator(liquidity_mode="warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_default = sim_default.run(
                weights=weights, returns=returns, daily_volatility=daily_vol, adv=adv
            )
        self.assertEqual(len(caught), 0)
        self.assertTrue((out_default["daily_summary"]["impact_cost"] == 0.0).all())
        self.assertTrue((out_default["daily_summary"]["n_liquidity_violations"] == 0).all())
        self.assertTrue(out_default["liquidity_violations"].empty)

        # Explicitly enabled use_market_impact=True: computes impact & records ADV violations
        sim_impact = BacktestSimulator(use_market_impact=True, liquidity_mode="warn")
        with warnings.catch_warnings(record=True) as caught_imp:
            warnings.simplefilter("always")
            out_impact = sim_impact.run(
                weights=weights, returns=returns, daily_volatility=daily_vol, adv=adv
            )
        self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught_imp))
        self.assertGreater(out_impact["daily_summary"].iloc[0]["impact_cost"], 0.0)
        self.assertGreater(len(out_impact["liquidity_violations"]), 0)


if __name__ == "__main__":
    unittest.main()
