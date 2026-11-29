"""
Unit tests for ForwardReturnTargetBuilder, PurgedWalkForwardCV, and ResearchScheduleSplitter.
"""

import unittest

import numpy as np
import pandas as pd

from src.validation import (
    ForwardReturnTargetBuilder,
    PurgedWalkForwardCV,
    ResearchScheduleSplitter,
)
from src.validation.splitters import (
    PurgedWalkForwardCV as DirectSplitter,
    ResearchScheduleSplitter as DirectScheduleSplitter,
)
from src.validation.target import ForwardReturnTargetBuilder as DirectTargetBuilder


class TestForwardReturnTargetBuilder(unittest.TestCase):
    """Test suite for continuous calendar-aligned forward returns and delisting settlement."""

    def test_package_export_identity(self) -> None:
        self.assertIs(ForwardReturnTargetBuilder, DirectTargetBuilder)
        self.assertIs(PurgedWalkForwardCV, DirectSplitter)
        self.assertIs(ResearchScheduleSplitter, DirectScheduleSplitter)

    def test_continuous_forward_return_compounding_and_no_quantile_target(self) -> None:
        dates = pd.bdate_range("2020-01-02", periods=10)
        rets_1 = np.array([0.01, 0.02, 0.03, -0.01, 0.04, 0.02, -0.02, 0.01, 0.015, 0.005])
        rets_2 = np.full(10, 0.005)

        df = pd.DataFrame(
            {
                "date": np.concatenate([dates, dates]),
                "permno": np.concatenate([np.full(10, 10001), np.full(10, 10002)]),
                "ret_adj": np.concatenate([rets_1, rets_2]),
            }
        ).set_index(["date", "permno"])

        builder = ForwardReturnTargetBuilder(holding_period=5, execution_lag=1)
        res = builder.build_target_panel(df)

        self.assertIn("fwd_ret_5d", res.columns)
        self.assertNotIn("target_quantile", res.columns)

        # At t = 0: enter at t=1 close, earn j=2..6 => rets_1[2:7]
        expected_t0 = float(np.prod(1.0 + rets_1[2:7]) - 1.0)
        self.assertAlmostEqual(res.loc[(dates[0], 10001), "fwd_ret_5d"], expected_t0, places=10)

        # At t = 3: enter at t=4 close, earn j=5..9 => rets_1[5:10]
        expected_t3 = float(np.prod(1.0 + rets_1[5:10]) - 1.0)
        self.assertAlmostEqual(res.loc[(dates[3], 10001), "fwd_ret_5d"], expected_t3, places=10)

        # At t = 4..9: t+6 exceeds calendar -> NaN
        p1_tail = res.xs(10001, level="permno")["fwd_ret_5d"].iloc[4:]
        self.assertTrue(p1_tail.isna().all())

    def test_mid_horizon_delisting_compounds_r_total_and_holds_zero_cash(self) -> None:
        dates = pd.bdate_range("2021-03-01", periods=10)
        df_dsi = pd.DataFrame({"date": dates, "vwretd": np.zeros(10)})

        rows = []
        # 10001: active full 10 days (baseline control)
        for d in dates:
            rows.append({"date": d, "permno": 10001, "ret_adj": 0.01, "is_delisting_day": False})

        # 10002: active on d[0..3], delists on d[3] with R_total = -0.35 (t=0 -> d[3] is t+3!)
        # For t=0: active at t+1 (d[1]), earns d[2]=+0.02, d[3]=-0.35, then 0% cash on d[4..6].
        # For t=2: d[3] (t+1) is delisting day -> CANNOT enter at t+1 close -> NaN!
        # For t=3: missing at t+1 (d[4]) -> NaN!
        rets_2 = [0.01, 0.03, 0.02, -0.35]
        for idx in range(4):
            rows.append({
                "date": dates[idx],
                "permno": 10002,
                "ret_adj": rets_2[idx],
                "is_delisting_day": idx == 3,
            })

        # 10003: missing at d[1] (t+1 for t=0), active d[0] and d[2..9] -> t=0 must be NaN
        for idx in range(10):
            if idx == 1:
                continue
            rows.append({"date": dates[idx], "permno": 10003, "ret_adj": 0.01, "is_delisting_day": False})

        df = pd.DataFrame(rows).set_index(["date", "permno"])
        builder = ForwardReturnTargetBuilder(holding_period=5, execution_lag=1, df_dsi=df_dsi)
        res = builder.build_target_panel(df)

        # t=0 for 10002: (1 + 0.02) * (1 - 0.35) * 1 * 1 * 1 - 1
        expected_delist_t0 = (1.0 + 0.02) * (1.0 - 0.35) - 1.0
        self.assertAlmostEqual(res.loc[(dates[0], 10002), "fwd_ret_5d"], expected_delist_t0, places=10)

        # t=1 for 10002: active at t+1 (d[2]), earns d[3]=-0.35, cash d[4..7] => -0.35
        self.assertAlmostEqual(res.loc[(dates[1], 10002), "fwd_ret_5d"], -0.35, places=10)

        # t=2 for 10002: delists at t+1 (d[3]) -> cannot enter -> NaN
        self.assertTrue(np.isnan(res.loc[(dates[2], 10002), "fwd_ret_5d"]))
        # t=3 for 10002: absent at t+1 (d[4]) -> NaN
        self.assertTrue(np.isnan(res.loc[(dates[3], 10002), "fwd_ret_5d"]))

        # 10003 at t=0: absent at t+1 (d[1]) -> NaN
        self.assertTrue(np.isnan(res.loc[(dates[0], 10003), "fwd_ret_5d"]))


class TestPurgedWalkForwardCV(unittest.TestCase):
    """Test suite verifying strict 6-trading-day purge (T_val - 6 excluded, T_val - 7 last included)."""

    def test_exact_six_day_purge_boundary_t_val_minus_7(self) -> None:
        dates = pd.bdate_range("2018-01-02", periods=120)
        permnos = [10001, 10002, 10003]
        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        df = pd.DataFrame({"feat": np.arange(len(idx), dtype=float)}, index=idx)

        splitter = PurgedWalkForwardCV(n_splits=5, purge_days=6, embargo_days=0)
        self.assertEqual(splitter.get_n_splits(), 5)

        splits = list(splitter.split(df))
        self.assertEqual(len(splits), 5)

        prev_val_max = None
        for train_idx, val_idx in splits:
            self.assertEqual(len(np.intersect1d(train_idx, val_idx)), 0)
            train_dates = df.iloc[train_idx].index.get_level_values("date").unique()
            val_dates = df.iloc[val_idx].index.get_level_values("date").unique()

            t_val = val_dates.min()
            val_start_pos = dates.get_loc(t_val)
            train_end_pos = dates.get_loc(train_dates.max())

            # T_val - 7 must be the exact last included training date; T_val - 6 .. T_val - 1 excluded
            self.assertEqual(train_end_pos, val_start_pos - 7)
            for k in range(1, 7):
                self.assertNotIn(dates[val_start_pos - k], train_dates)

            if prev_val_max is not None:
                self.assertGreater(t_val, prev_val_max)
            prev_val_max = val_dates.max()

    def test_canonical_calendar_purge_with_missing_panel_dates(self) -> None:
        cal_dates = pd.bdate_range("2020-01-01", periods=60)
        # Drop 2 dates from panel inside potential purge window
        panel_dates = cal_dates.delete([25, 27])
        df = pd.DataFrame(
            {
                "date": np.repeat(panel_dates, 2),
                "permno": np.tile([10001, 10002], len(panel_dates)),
                "x": np.arange(len(panel_dates) * 2, dtype=float),
            }
        )

        splitter = PurgedWalkForwardCV(
            n_splits=3, purge_days=6, embargo_days=0, min_train_dates=20, calendar_dates=cal_dates
        )
        for train_idx, val_idx in splitter.split(df):
            train_dates = pd.to_datetime(df.iloc[train_idx]["date"]).unique()
            val_dates = pd.to_datetime(df.iloc[val_idx]["date"]).unique()
            val_pos = cal_dates.get_loc(val_dates.min())
            train_end_pos = cal_dates.get_loc(train_dates.max())
            self.assertLessEqual(train_end_pos, val_pos - 7)


class TestResearchScheduleSplitter(unittest.TestCase):
    """Test suite for frozen 2015-2021 dev, 2022-2023 val, and 2024 test regime splits."""

    def setUp(self) -> None:
        self.dates = pd.bdate_range("2015-01-02", "2024-12-31")
        # Remove Christmas Day 2024-12-25 so Dec 20 -> Dec 31 has exact 6 trading days
        self.dates = self.dates[self.dates != pd.Timestamp("2024-12-25")]
        permnos = [10001, 10002]
        idx = pd.MultiIndex.from_product([self.dates, permnos], names=["date", "permno"])
        self.df = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)

    def test_dev_folds_quarantine_and_six_day_purge(self) -> None:
        splitter = ResearchScheduleSplitter(calendar_dates=self.dates)
        self.assertEqual(splitter.get_n_splits(), 4)

        dev_folds = list(splitter.iter_dev_splits(self.df))
        self.assertEqual([yr for yr, _, _ in dev_folds], [2018, 2019, 2020, 2021])

        for yr, train_idx, val_idx in dev_folds:
            train_dates = self.df.iloc[train_idx].index.get_level_values("date").unique()
            val_dates = self.df.iloc[val_idx].index.get_level_values("date").unique()

            # Zero 2022-2024 dates may appear in any dev fold
            self.assertTrue((train_dates < pd.Timestamp("2022-01-01")).all())
            self.assertTrue((val_dates < pd.Timestamp("2022-01-01")).all())
            self.assertEqual(set(val_dates.year), {yr})

            # Strict 6-trading-day purge: T_val - 7 is last included training date
            val_pos = self.dates.get_loc(val_dates.min())
            train_end_pos = self.dates.get_loc(train_dates.max())
            self.assertEqual(train_end_pos, val_pos - 7)
            for k in range(1, 7):
                self.assertNotIn(self.dates[val_pos - k], train_dates)

    def test_quarantined_val_and_untouched_final_test_splits(self) -> None:
        splitter = ResearchScheduleSplitter(calendar_dates=self.dates)

        # Quarantined Validation: 2022-2023
        v_train_idx, v_val_idx = splitter.get_quarantined_val_split(self.df)
        v_train_dates = self.df.iloc[v_train_idx].index.get_level_values("date").unique()
        v_val_dates = self.df.iloc[v_val_idx].index.get_level_values("date").unique()
        self.assertTrue((v_train_dates < pd.Timestamp("2022-01-01")).all())
        self.assertEqual(set(v_val_dates.year), {2022, 2023})
        self.assertEqual(
            self.dates.get_loc(v_train_dates.max()),
            self.dates.get_loc(v_val_dates.min()) - 7,
        )

        # Untouched Final Test: 2024-01-02 to 2024-12-20
        t_train_idx, t_test_idx = splitter.get_final_test_split(self.df)
        t_train_dates = self.df.iloc[t_train_idx].index.get_level_values("date").unique()
        t_test_dates = self.df.iloc[t_test_idx].index.get_level_values("date").unique()
        self.assertTrue((t_train_dates < pd.Timestamp("2024-01-01")).all())
        self.assertGreaterEqual(t_test_dates.min(), pd.Timestamp("2024-01-02"))
        self.assertEqual(t_test_dates.max(), pd.Timestamp("2024-12-20"))
        self.assertEqual(
            self.dates.get_loc(t_train_dates.max()),
            self.dates.get_loc(t_test_dates.min()) - 7,
        )


if __name__ == "__main__":
    unittest.main()
