"""
Unit tests for src/evaluation (daily rf excess returns, CircularBlockBootstrap,
Newey-West HAC L=5, BH/BY multiple-testing correction, and Alphalens default).
"""

import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.evaluation import (
    AlphalensAdapter,
    CircularBlockBootstrap,
    MultipleTestingEvaluator,
    PRE_SPECIFIED_HYPOTHESES,
    PerformanceAttribution,
    benjamini_hochberg,
    benjamini_yekutieli,
    compute_drawdowns,
    compute_excess_returns,
    compute_newey_west_hac_se,
    compute_risk_ratios,
)
from src.evaluation.alphalens_adapter import AlphalensAdapter as DirectAdapter
from src.evaluation.bootstrap import CircularBlockBootstrap as DirectBootstrap
from src.evaluation.fdr import MultipleTestingEvaluator as DirectFDR
from src.evaluation.metrics import (
    PerformanceAttribution as DirectAttribution,
    compute_drawdowns as direct_drawdowns,
    compute_risk_ratios as direct_risk_ratios,
)


class TestPerformanceMetricsAndExcessReturns(unittest.TestCase):
    """Tests for daily ff.factors_daily.rf excess returns, drawdowns, and Alphalens default."""

    def test_package_export_and_alphalens_disabled_default(self) -> None:
        self.assertIs(PerformanceAttribution, DirectAttribution)
        self.assertIs(AlphalensAdapter, DirectAdapter)
        self.assertIs(CircularBlockBootstrap, DirectBootstrap)
        self.assertIs(MultipleTestingEvaluator, DirectFDR)
        self.assertIs(compute_drawdowns, direct_drawdowns)
        self.assertIs(compute_risk_ratios, direct_risk_ratios)

        self.assertFalse(AlphalensAdapter.DEFAULT_RUN_ALPHALENS)
        self.assertFalse(AlphalensAdapter().run_alphalens)

    def test_daily_rf_excess_returns_and_missing_rf_guard(self) -> None:
        dates = pd.bdate_range("2022-02-01", periods=5)
        rets = pd.Series([0.02, -0.01, 0.03, -0.02, 0.015], index=dates)
        rf_df = pd.DataFrame(
            {"date": dates, "rf": [0.0001, 0.0002, 0.0001, 0.0003, 0.0002]}
        )

        # Must raise if neither rf_series nor explicit risk_free_rate is given
        with self.assertRaises(ValueError):
            compute_excess_returns(rets)
        with self.assertRaises(ValueError):
            compute_risk_ratios(rets)
        with self.assertRaises(ValueError):
            PerformanceAttribution().evaluate(
                pd.DataFrame({"gross_return": rets, "net_return": rets}, index=dates)
            )

        # Must raise if rf_series is missing dates
        with self.assertRaises(ValueError):
            compute_excess_returns(rets, rf_series=rf_df.iloc[:-1])

        excess = compute_excess_returns(rets, rf_series=rf_df)
        expected_excess = rets.to_numpy() - rf_df["rf"].to_numpy()
        np.testing.assert_allclose(excess.to_numpy(), expected_excess, rtol=1e-12)

        ratios = compute_risk_ratios(rets, rf_series=rf_df, trading_days_per_year=252)
        expected_ann_ex = float(np.mean(expected_excess)) * 252.0
        expected_ex_vol = float(np.std(expected_excess, ddof=1)) * np.sqrt(252.0)
        expected_sharpe = expected_ann_ex / expected_ex_vol

        self.assertAlmostEqual(ratios["annualized_excess_return"], expected_ann_ex, places=12)
        self.assertAlmostEqual(ratios["annualized_excess_volatility"], expected_ex_vol, places=12)
        self.assertAlmostEqual(ratios["excess_sharpe_ratio"], expected_sharpe, places=12)
        self.assertAlmostEqual(ratios["sharpe_ratio"], expected_sharpe, places=12)

        # Explicit synthetic risk_free_rate=0.0 fallback works cleanly
        ratios_zero = compute_risk_ratios(rets, risk_free_rate=0.0)
        self.assertAlmostEqual(
            ratios_zero["excess_sharpe_ratio"],
            (float(rets.mean()) * 252.0) / (float(rets.std(ddof=1)) * np.sqrt(252.0)),
            places=12,
        )

    def test_attribution_with_daily_rf_series_and_drawdowns(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=5)
        rets = pd.Series([0.10, -0.20, -0.10, 0.50, 0.00], index=dates)
        dd = compute_drawdowns(rets)
        self.assertAlmostEqual(dd["max_drawdown"], 0.28, places=12)
        self.assertEqual(dd["peak_date"], dates[0])
        self.assertEqual(dd["trough_date"], dates[2])
        self.assertEqual(dd["recovery_date"], dates[3])
        self.assertEqual(dd["max_drawdown_duration"], 2)

        rf = pd.Series([0.0002] * 5, index=dates)
        summary = pd.DataFrame(
            {
                "gross_return": [0.01, 0.02, -0.005, 0.015, 0.005],
                "net_return": [0.009, 0.019, -0.006, 0.014, 0.004],
                "turnover": [0.2] * 5,
                "fee_cost": [0.0005] * 5,
                "impact_cost": [0.0] * 5,
                "borrow_cost": [0.0005] * 5,
                "total_cost": [0.001] * 5,
            },
            index=dates,
        )
        report = PerformanceAttribution().evaluate(summary, rf_series=rf)
        self.assertIn("gross_excess_returns", report)
        self.assertIn("net_excess_returns", report)
        self.assertAlmostEqual(
            report["cost_decomposition"]["gross_minus_net_annualized_return"],
            report["cost_decomposition"]["annualized_total_cost_drag_bps"] / 10_000.0,
            places=12,
        )

    def test_alphalens_adapter_when_explicitly_invoked(self) -> None:
        rng = np.random.default_rng(5)
        dates = pd.bdate_range("2021-01-04", periods=50)
        permnos = [20000 + i for i in range(15)]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        prices = pd.DataFrame(
            100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=(50, 15)), axis=0),
            index=dates,
            columns=permnos,
        )
        preds = pd.DataFrame({"predicted_rank": rng.uniform(0.0, 1.0, size=len(idx))}, index=idx)

        adapter = AlphalensAdapter(periods=(1, 5, 10), quantiles=3, max_loss=1.0)
        with redirect_stdout(io.StringIO()):
            factor_data = adapter.build_factor_data(preds, prices)
            metrics = adapter.compute_factor_metrics(factor_data)
        self.assertIn("mean_ic", metrics)


class TestCircularBlockBootstrap(unittest.TestCase):
    """Tests for Circular Block Bootstrap defaults, wrapping, seed=42, and joint covariance."""

    def test_defaults_circular_wrapping_and_reproducibility(self) -> None:
        boot = CircularBlockBootstrap()
        self.assertEqual(boot.block_length, 5)
        self.assertEqual(boot.SENSITIVITY_BLOCK_LENGTHS, (5, 10, 21))
        self.assertEqual(boot.n_boot, 10_000)
        self.assertEqual(boot.seed, 42)

        # Verify circular wrapping z_{T+j} = z_j in generated indices
        idx = CircularBlockBootstrap.generate_bootstrap_indices(
            n_obs=12, block_length=5, n_boot=200, seed=42
        )
        self.assertEqual(idx.shape, (200, 12))
        self.assertTrue((idx >= 0).all() and (idx < 12).all())
        # Any block starting at 10 with length 5 wraps as [10, 11, 0, 1, 2]
        found_wrap = False
        for row in idx:
            for col in (0, 5):
                if col + 4 < 12 and row[col] == 10:
                    self.assertEqual(list(row[col : col + 5]), [10, 11, 0, 1, 2])
                    found_wrap = True
        self.assertTrue(found_wrap)

        # Reproducibility with seed=42
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2020-01-02", periods=60)
        rets = pd.DataFrame(
            {
                "strat_a": rng.normal(0.001, 0.01, size=60),
                "strat_b": rng.normal(0.0005, 0.012, size=60),
            },
            index=dates,
        )
        ics = pd.DataFrame(
            {
                "strat_a": rng.normal(0.03, 0.05, size=60),
                "strat_b": rng.normal(0.01, 0.05, size=60),
            },
            index=dates,
        )
        r1 = CircularBlockBootstrap(block_length=5, n_boot=500, seed=42).run(rets, ic_df=ics)
        r2 = CircularBlockBootstrap(block_length=5, n_boot=500, seed=42).run(rets, ic_df=ics)
        pd.testing.assert_frame_equal(r1["summary_table"], r2["summary_table"])

        # CI nesting: 99% CI contains 95% CI which contains point estimate
        for strat in ("strat_a", "strat_b"):
            res = r1["results"][strat]
            for key in ("mean_daily_return", "annualized_sharpe", "mean_daily_ic"):
                pt = res[key]
                lo95, hi95 = res[f"{key}_ci95"]
                lo99, hi99 = res[f"{key}_ci99"]
                self.assertLessEqual(lo99, lo95)
                self.assertLessEqual(lo95, pt)
                self.assertLessEqual(pt, hi95)
                self.assertLessEqual(hi95, hi99)

    def test_joint_covariance_preservation_and_sensitivity_blocks(self) -> None:
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2021-01-04", periods=120)
        common = rng.normal(0.0008, 0.01, size=120)
        s1 = common + rng.normal(0.0, 0.002, size=120)
        s2 = common + rng.normal(0.0, 0.002, size=120)
        rets = pd.DataFrame({"s1": s1, "s2": s2}, index=dates)

        # Because Z_t is resampled jointly by date, bootstrap spread (s1 - s2) variance
        # remains tiny while individual variances remain ~ 0.01^2 (covariance preserved!).
        boot = CircularBlockBootstrap(block_length=5, n_boot=1000, seed=42)
        out = boot.run(rets, return_distributions=True)
        # Also verify joint correlation of (s1 - s2) CI is much tighter than s1 CI
        diff_rets = pd.DataFrame({"s1": s1, "diff": s1 - s2}, index=dates)
        out_diff = boot.run(diff_rets)
        w_s1 = (
            out_diff["results"]["s1"]["mean_daily_return_ci95"][1]
            - out_diff["results"]["s1"]["mean_daily_return_ci95"][0]
        )
        w_diff = (
            out_diff["results"]["diff"]["mean_daily_return_ci95"][1]
            - out_diff["results"]["diff"]["mean_daily_return_ci95"][0]
        )
        self.assertLess(w_diff, 0.5 * w_s1)
        self.assertEqual(out["distributions"]["mean_daily_return"].shape, (1000, 2))

        sens = boot.run_sensitivity(rets, block_lengths=(5, 10, 21))
        self.assertEqual(set(sens.keys()), {5, 10, 21})


class TestMultipleTestingAndFDR(unittest.TestCase):
    """Tests for Newey-West HAC (L=5), one-sided upper-tail p-values, and BH/BY FDR."""

    def test_newey_west_hac_exact_formula_and_autocorrelation_inflation(self) -> None:
        x = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.04, 0.01, 0.02, -0.005, 0.015])
        n = len(x)
        mu = float(np.mean(x))
        e = x - mu
        lrv = float(np.dot(e, e)) / n
        for lag in range(1, 6):
            gamma_l = float(np.dot(e[lag:], e[:-lag])) / n
            lrv += 2.0 * (1.0 - lag / 6.0) * gamma_l
        expected_se = float(np.sqrt(lrv / n))
        expected_t = mu / expected_se
        expected_p = float(norm.sf(expected_t))

        res = compute_newey_west_hac_se(x, max_lags=5)
        self.assertAlmostEqual(res["mean_daily"], mu, places=12)
        self.assertAlmostEqual(res["hac_se"], expected_se, places=12)
        self.assertAlmostEqual(res["t_stat"], expected_t, places=12)
        self.assertAlmostEqual(res["p_value"], expected_p, places=12)

        # Positively autocorrelated AR(1) series has larger HAC SE than iid SE
        rng = np.random.default_rng(123)
        ar = np.zeros(300)
        for t in range(1, 300):
            ar[t] = 0.6 * ar[t - 1] + rng.normal(0.001, 0.01)
        res_ar = compute_newey_west_hac_se(ar, max_lags=5)
        iid_se = float(np.std(ar, ddof=0) / np.sqrt(300))
        self.assertGreater(res_ar["hac_se"], iid_se)

        # Negative mean gives one-sided upper-tail p_value > 0.5
        neg = -np.abs(x) - 0.01
        self.assertGreater(compute_newey_west_hac_se(neg, max_lags=5)["p_value"], 0.5)

    def test_analytical_bh_and_by_adjusted_p_values_m5(self) -> None:
        p_vals = [0.004, 0.015, 0.030, 0.200, 0.800]
        bh_p, bh_rej = benjamini_hochberg(p_vals, q=0.05)
        by_p, by_rej = benjamini_yekutieli(p_vals, q=0.05)

        expected_bh = np.array([0.020, 0.0375, 0.050, 0.250, 0.800])
        np.testing.assert_allclose(bh_p, expected_bh, rtol=1e-12)
        self.assertEqual(list(bh_rej), [True, True, True, False, False])

        c_5 = sum(1.0 / i for i in range(1, 6))
        expected_by = np.minimum(1.0, expected_bh * c_5)
        np.testing.assert_allclose(by_p, expected_by, rtol=1e-12)
        self.assertEqual(list(by_rej), [True, False, False, False, False])

        # Verify step-up monotonicity clamping when higher rank produces smaller ratio
        p_clamp = [0.002, 0.019, 0.020, 0.450, 0.400]
        bh_c, _ = benjamini_hochberg(p_clamp, q=0.05)
        # k=4 (0.400) raw = 5/4*0.400 = 0.500, k=5 (0.450) raw = 5/5*0.450 = 0.450 => clamped to 0.450
        self.assertAlmostEqual(bh_c[4], 0.450, places=12)
        self.assertAlmostEqual(bh_c[3], 0.450, places=12)

    def test_pre_specified_m5_family_and_h5_construction(self) -> None:
        self.assertEqual(len(PRE_SPECIFIED_HYPOTHESES), 5)
        dates = pd.bdate_range("2022-01-03", periods=100)
        rng = np.random.default_rng(42)

        lgb_lo = pd.Series(0.002 + rng.normal(0.0, 0.005, size=100), index=dates)
        cw = pd.Series(0.0005 + rng.normal(0.0, 0.005, size=100), index=dates)
        h5_series = MultipleTestingEvaluator.build_h5_active_spread(lgb_lo, cw)
        np.testing.assert_allclose(h5_series.to_numpy(), (lgb_lo - cw).to_numpy(), rtol=1e-12)

        hyp_dict = {
            "H_1": pd.Series(rng.normal(0.0001, 0.01, size=100), index=dates),
            "H_2": pd.Series(rng.normal(0.0005, 0.01, size=100), index=dates),
            "H_3": pd.Series(rng.normal(0.0010, 0.01, size=100), index=dates),
            "H_4": pd.Series(0.0030 + rng.normal(0.0, 0.005, size=100), index=dates),
            "H_5": h5_series,
        }

        evaluator = MultipleTestingEvaluator(max_lags=5, fdr_alpha=0.05)
        table = evaluator.evaluate_hypotheses(hyp_dict, require_exact_five=True)
        self.assertEqual(list(table.index), ["H_1", "H_2", "H_3", "H_4", "H_5"])
        for col in ("mean_daily", "hac_se", "t_stat", "p_value", "bh_adj_p", "bh_reject", "by_adj_p", "by_reject"):
            self.assertIn(col, table.columns)
        self.assertTrue(bool(table.loc["H_4", "bh_reject"]))
        # BY is strictly more conservative than BH
        self.assertTrue((table["by_adj_p"] >= table["bh_adj_p"] - 1e-12).all())

        # Reject missing or extra hypotheses when require_exact_five=True
        with self.assertRaises(ValueError):
            evaluator.evaluate_hypotheses({"H_1": hyp_dict["H_1"]}, require_exact_five=True)


if __name__ == "__main__":
    unittest.main()
