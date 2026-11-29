"""
Unit tests for src/models (WalkForwardModelEngine, ConstrainedLightGBMTuner,
RidgeTuner, leaf concentration diagnostics, and Phase 3.5 benchmarks).
"""

import unittest

import numpy as np
import pandas as pd

from src.models import (
    AlignedFiveFactorHeuristic,
    CapWeightedUniverseBenchmark,
    ConstrainedLightGBMTuner,
    RidgeTuner,
    StandaloneMomentumBenchmark,
    WalkForwardModelEngine,
    compute_leaf_concentration_diagnostic,
)
from src.models.walk_forward import WalkForwardModelEngine as DirectEngine
from src.validation import (
    ForwardReturnTargetBuilder,
    PurgedWalkForwardCV,
    ResearchScheduleSplitter,
)


class TestModelsAndBenchmarks(unittest.TestCase):
    """Test suite for constrained LightGBM, Ridge tuning, diagnostics, and benchmarks."""

    @staticmethod
    def _build_multi_year_signal_panel(
        start: str = "2015-01-02",
        end: str = "2024-12-31",
        n_permnos: int = 20,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(start, end)
        dates = dates[dates != pd.Timestamp("2024-12-25")]
        permnos = [10000 + i for i in range(n_permnos)]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        n = len(idx)

        mom_z = rng.normal(0.0, 1.0, size=n)
        rev_z = rng.normal(0.0, 1.0, size=n)
        vol_z = rng.normal(0.0, 1.0, size=n)
        beta_z = rng.normal(0.0, 1.0, size=n)
        to_z = rng.normal(0.0, 1.0, size=n)

        df = pd.DataFrame(
            {
                "mom_12_1": mom_z * 0.15,
                "mom_12_1_z": mom_z,
                "rev_1m_z": rev_z,
                "vol_63d_z": vol_z,
                "beta_252d_z": beta_z,
                "turnover_21d_z": to_z,
                "mom_12_1_missing": np.zeros(n, dtype="float64"),
                "rev_1m_missing": np.zeros(n, dtype="float64"),
                "vol_63d_missing": np.zeros(n, dtype="float64"),
                "beta_252d_missing": np.zeros(n, dtype="float64"),
                "turnover_21d_missing": np.zeros(n, dtype="float64"),
                "prc": np.full(n, 50.0),
                "shrout": np.full(n, 10_000.0),
            },
            index=idx,
        )

        # Inject predictive signal so signal at t drives t+2..t+6 returns
        composite = mom_z - 0.5 * rev_z - 0.4 * vol_z - 0.3 * beta_z - 0.3 * to_z
        lag_sig = pd.Series(composite, index=idx).groupby(level="permno").shift(3).fillna(0.0)
        df["ret_adj"] = 0.005 * lag_sig + rng.normal(0.0, 0.01, size=n)

        builder = ForwardReturnTargetBuilder(holding_period=5, execution_lag=1)
        df = builder.build_target_panel(df)
        return df, dates

    def test_package_export_identity(self) -> None:
        self.assertIs(WalkForwardModelEngine, DirectEngine)

    def test_walk_forward_continuous_target_and_leaf_diagnostics(self) -> None:
        panel, _ = self._build_multi_year_signal_panel(
            start="2020-01-02", end="2021-06-30", n_permnos=25, seed=7
        )
        # Subset for fast unit verification with small min_child_samples
        import lightgbm as lgb

        est = lgb.LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )
        engine = WalkForwardModelEngine(
            estimator=est,
            cv_splitter=PurgedWalkForwardCV(n_splits=4, purge_days=6),
            target_col="fwd_ret_5d",
            early_stopping_rounds=20,
        )
        results = engine.fit_predict(panel)

        self.assertEqual(len(engine.fold_models_), 4)
        self.assertEqual(len(engine.leaf_diagnostics_), 4)
        self.assertEqual(
            set(engine.feature_cols_),
            {
                "mom_12_1_z",
                "rev_1m_z",
                "vol_63d_z",
                "beta_252d_z",
                "turnover_21d_z",
                "mom_12_1_missing",
                "rev_1m_missing",
                "vol_63d_missing",
                "beta_252d_missing",
                "turnover_21d_missing",
            },
        )
        ic_stats = engine.evaluate_ic(results)
        self.assertGreater(ic_stats["mean_ic"], 0.15)
        for diag in engine.leaf_diagnostics_:
            self.assertGreaterEqual(diag["min_unique_permnos_per_leaf"], 1)
            self.assertGreater(diag["max_single_stock_share"], 0.0)
            self.assertLessEqual(diag["max_single_stock_share"], 1.0)

    def test_constrained_lightgbm_tuner_defaults_validation_and_regime_eval(self) -> None:
        # Verify exact Phase 3.5 default grid
        default_tuner = ConstrainedLightGBMTuner()
        self.assertEqual(
            default_tuner.depth_leaves_grid,
            {2: (3, 4), 3: (4, 6, 7, 8), 4: (7, 10, 14)},
        )
        self.assertEqual(default_tuner.min_child_samples_grid, (250, 500, 1000))
        self.assertEqual(default_tuner.learning_rate_grid, (0.01, 0.03, 0.05))
        self.assertEqual(default_tuner.subsample, 0.8)
        self.assertEqual(default_tuner.subsample_freq, 1)
        self.assertEqual(default_tuner.colsample_bytree, 0.8)

        for depth, leaves in default_tuner.depth_leaves_grid.items():
            for lv in leaves:
                self.assertLessEqual(lv, 2**depth)

        # Reject num_leaves > 2^max_depth
        with self.assertRaises(ValueError):
            ConstrainedLightGBMTuner(depth_leaves_grid={2: (3, 5)})
        with self.assertRaises(ValueError):
            ConstrainedLightGBMTuner(depth_leaves_grid={5: (10,)})

        # Full 2015-2024 schedule tuning + quarantined val + untouched test
        panel, dates = self._build_multi_year_signal_panel(
            start="2015-01-02", end="2024-12-31", n_permnos=12, seed=11
        )
        splitter = ResearchScheduleSplitter(calendar_dates=dates)
        tuner = ConstrainedLightGBMTuner(
            depth_leaves_grid={2: (3, 4), 3: (6, 8)},
            min_child_samples_grid=(50,),
            learning_rate_grid=(0.05,),
            n_estimators=60,
            early_stopping_rounds=15,
            n_jobs=1,
        )
        tune_out = tuner.tune(panel, splitter=splitter)

        self.assertEqual(len(tune_out["tuning_results"]), 4)
        self.assertLessEqual(
            tune_out["best_params"]["num_leaves"],
            2 ** tune_out["best_params"]["max_depth"],
        )
        self.assertEqual(tune_out["best_params"]["subsample_freq"], 1)
        self.assertGreater(tune_out["best_ic_summary"]["mean_ic"], 0.10)

        dev_dates = tune_out["dev_oof_predictions"].index.get_level_values("date").unique()
        self.assertEqual(set(dev_dates.year), {2018, 2019, 2020, 2021})

        # Frozen refit on quarantined 2022-2023 validation and 2024 test
        v_train, v_val = splitter.get_quarantined_val_split(panel)
        val_out = tuner.fit_frozen_and_predict(panel, v_train, v_val)
        self.assertGreater(val_out["ic_summary"]["mean_ic"], 0.10)
        self.assertIn("max_single_stock_share", val_out["leaf_diagnostic"])

        t_train, t_test = splitter.get_final_test_split(panel)
        test_out = tuner.fit_frozen_and_predict(panel, t_train, t_test)
        test_dates = test_out["predictions"].index.get_level_values("date").unique()
        self.assertEqual(test_dates.max(), pd.Timestamp("2024-12-20"))

    def test_ridge_tuner_and_benchmarks(self) -> None:
        panel, dates = self._build_multi_year_signal_panel(
            start="2015-01-02", end="2024-12-31", n_permnos=12, seed=21
        )
        splitter = ResearchScheduleSplitter(calendar_dates=dates)

        # 1. Ridge Tuner
        ridge_tuner = RidgeTuner()
        self.assertEqual(ridge_tuner.alphas, (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0))
        ridge_out = ridge_tuner.tune(panel, splitter=splitter)
        self.assertIn(ridge_out["best_alpha"], ridge_tuner.alphas)
        self.assertGreater(ridge_out["best_ic_summary"]["mean_ic"], 0.10)

        v_train, v_val = splitter.get_quarantined_val_split(panel)
        ridge_val = ridge_tuner.fit_frozen_and_predict(panel, v_train, v_val)
        self.assertGreater(ridge_val["ic_summary"]["mean_ic"], 0.10)

        # 2. Standalone 12-1 Momentum benchmark
        mom_bench = StandaloneMomentumBenchmark()
        mom_preds = mom_bench.predict(panel)
        pd.testing.assert_series_equal(
            mom_preds["pred"], panel.loc[mom_preds.index, "mom_12_1"], check_names=False
        )

        # 3. Aligned 5-Factor Heuristic
        heur_bench = AlignedFiveFactorHeuristic()
        heur_preds = heur_bench.predict(panel)
        expected_heur = (
            panel["mom_12_1_z"]
            - panel["rev_1m_z"]
            - panel["vol_63d_z"]
            - panel["beta_252d_z"]
            - panel["turnover_21d_z"]
        )
        pd.testing.assert_series_equal(
            heur_preds["pred"], expected_heur.loc[heur_preds.index], check_names=False
        )

        # 4. Top-500 Cap-Weighted Universe benchmark (exact lagged cap verification)
        d0, d1, d2 = pd.bdate_range("2022-01-03", periods=3)
        cw_df = pd.DataFrame(
            [
                # d0 caps: 101 = 200M, 102 = 100M => d1 weights = [2/3, 1/3]
                {"date": d0, "permno": 101, "prc": -20.0, "shrout": 10_000.0, "ret_adj": 0.01},
                {"date": d0, "permno": 102, "prc": 10.0, "shrout": 10_000.0, "ret_adj": 0.02},
                # d1 returns: +0.03 and -0.06 => weighted = 2/3*(0.03) + 1/3*(-0.06) = 0.0
                # d1 caps: 101 = 300M, 102 = 100M => d2 weights = [3/4, 1/4]
                {"date": d1, "permno": 101, "prc": 30.0, "shrout": 10_000.0, "ret_adj": 0.03},
                {"date": d1, "permno": 102, "prc": 10.0, "shrout": 10_000.0, "ret_adj": -0.06},
                # d2 returns: +0.04 and +0.08 => weighted = 0.75*0.04 + 0.25*0.08 = 0.05
                {"date": d2, "permno": 101, "prc": 31.2, "shrout": 10_000.0, "ret_adj": 0.04},
                {"date": d2, "permno": 102, "prc": 10.8, "shrout": 10_000.0, "ret_adj": 0.08},
            ]
        )
        cw_res = CapWeightedUniverseBenchmark().compute_returns(cw_df)
        self.assertEqual(list(cw_res.index), [d1, d2])
        self.assertAlmostEqual(cw_res.loc[d1, "cap_weighted_return"], 0.0, places=12)
        self.assertAlmostEqual(cw_res.loc[d2, "cap_weighted_return"], 0.05, places=12)

    def test_zero_variance_ic_protection_and_leaf_diag_empty(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=3)
        permnos = [10001, 10002, 10003, 10004]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        results_df = pd.DataFrame(
            {
                "pred": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 1.0, 2.0, 3.0, 4.0],
                "actual": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0],
                "fold": [1] * 12,
            },
            index=idx,
        )

        engine = WalkForwardModelEngine()
        ic_stats = engine.evaluate_ic(results_df)
        self.assertAlmostEqual(ic_stats["daily_ic"].loc[dates[0]], 1.0, places=10)
        self.assertTrue(np.isnan(ic_stats["daily_ic"].loc[dates[1]]))
        self.assertTrue(np.isnan(ic_stats["daily_ic"].loc[dates[2]]))
        self.assertEqual(ic_stats["n_valid_dates"], 1)

        empty_diag = compute_leaf_concentration_diagnostic(engine.estimator, pd.DataFrame())
        self.assertEqual(empty_diag["n_samples"], 0)


if __name__ == "__main__":
    unittest.main()
