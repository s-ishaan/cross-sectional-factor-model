"""
Unit tests for CrossSectionalFeatureEngine (Phase 3.5 exact 5-factor spec) using unittest.
"""

import unittest

import numpy as np
import pandas as pd

from src.features import (
    CrossSectionalFeatureEngine,
    DEFAULT_FACTOR_COLUMNS,
    DEFAULT_MISSING_INDICATOR_COLUMNS,
)
from src.features.engine import CrossSectionalFeatureEngine as DirectEngine


class TestCrossSectionalFeatureEngine(unittest.TestCase):
    """Test suite for calendar-aligned 5-factor calculation, MAD winsorization, Z-score, and imputation."""

    @staticmethod
    def _build_panel_and_dsi(
        n_permnos: int = 12,
        n_days: int = 270,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2015-01-02", periods=n_days)
        permnos = [10000 + i for i in range(n_permnos)]

        mkt_rets = rng.normal(loc=0.0003, scale=0.01, size=n_days)
        df_dsi = pd.DataFrame({"date": dates, "vwretd": mkt_rets})

        records = []
        for i, p in enumerate(permnos):
            beta_true = 0.6 + 0.1 * i
            idio = rng.normal(loc=0.0001, scale=0.015, size=n_days)
            rets = beta_true * mkt_rets + idio
            prc = 50.0 * np.cumprod(1.0 + rets)
            vol = rng.integers(100_000, 1_000_000, size=n_days).astype(float)
            shrout = np.full(n_days, 20_000.0 + 1_000.0 * i, dtype=float)
            for d, r, px, v, s in zip(dates, rets, prc, vol, shrout):
                records.append(
                    {
                        "date": d,
                        "permno": p,
                        "ret_adj": float(r),
                        "prc": float(px),
                        "vol": float(v),
                        "shrout": float(s),
                    }
                )
        return pd.DataFrame(records), df_dsi

    def test_package_export_and_exact_five_factors(self) -> None:
        self.assertIs(CrossSectionalFeatureEngine, DirectEngine)
        self.assertEqual(
            DEFAULT_FACTOR_COLUMNS,
            ("mom_12_1", "rev_1m", "vol_63d", "beta_252d", "turnover_21d"),
        )
        self.assertEqual(
            DEFAULT_MISSING_INDICATOR_COLUMNS,
            (
                "mom_12_1_missing",
                "rev_1m_missing",
                "vol_63d_missing",
                "beta_252d_missing",
                "turnover_21d_missing",
            ),
        )

    def test_exact_five_factors_and_minimum_observation_thresholds(self) -> None:
        n_days = 260
        dates = pd.bdate_range("2018-01-02", periods=n_days)
        rng = np.random.default_rng(12)
        vwretd = rng.normal(0.0005, 0.012, size=n_days)
        df_dsi = pd.DataFrame({"date": dates, "vwretd": vwretd})

        # Asset 10001: full 260 days; days 0..238 ~ +0.002+0.8*m, days 239..259 ~ -0.02
        rets_1 = np.where(np.arange(n_days) < 239, 0.002 + 0.8 * vwretd, -0.02)
        vols_1 = np.linspace(100_000.0, 200_000.0, n_days)
        shrout_1 = np.full(n_days, 10_000.0)  # shrout * 1000 = 10,000,000

        # Asset 10002: missing days inside windows to verify K thresholds and trading-calendar alignment
        rets_2 = 1.2 * vwretd + rng.normal(0.0, 0.005, size=n_days)
        # Drop rows 220..230 (11 trading days) from df for 10002 -> leaves 10 valid days in last 21 (<18 -> rev_1m NaN!)
        # wait: 260 - 21 = 239..259 are last 21 days; drop 245..249 (5 days) -> 16 valid in last 21 (<18 -> rev_1m & turnover NaN!)
        drop_mask_2 = (np.arange(n_days) >= 245) & (np.arange(n_days) <= 249)

        rows = []
        for idx in range(n_days):
            rows.append({
                "date": dates[idx],
                "permno": 10001,
                "ret_adj": float(rets_1[idx]),
                "prc": 50.0,
                "vol": float(vols_1[idx]),
                "shrout": float(shrout_1[idx]),
            })
            if not drop_mask_2[idx]:
                rows.append({
                    "date": dates[idx],
                    "permno": 10002,
                    "ret_adj": float(rets_2[idx]),
                    "prc": 40.0,
                    "vol": 50_000.0,
                    "shrout": 5_000.0,
                })

        df = pd.DataFrame(rows).set_index(["date", "permno"])
        engine = CrossSectionalFeatureEngine(df_dsi=df_dsi)
        res = engine.compute_raw_factors(df)

        t_date = dates[259]
        row1 = res.loc[(t_date, 10001)]

        # 1. mom_12_1: t-251 to t-21 => indices 8..238 inclusive (231 days)
        expected_mom = float(np.prod(1.0 + rets_1[8:239]) - 1.0)
        # 2. rev_1m: t-20 to t => indices 239..259 inclusive (21 days)
        expected_rev = float(np.prod(1.0 + rets_1[239:260]) - 1.0)
        # 3. vol_63d: trailing 63 days => indices 197..259 inclusive
        expected_vol = float(np.std(rets_1[197:260], ddof=1) * np.sqrt(252.0))
        # 4. beta_252d: trailing 252 days => indices 8..259 inclusive
        x = vwretd[8:260]
        y = rets_1[8:260]
        expected_beta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
        # 5. turnover_21d: trailing 21 days => mean(vol / (shrout * 1000))
        expected_to = float(np.mean(vols_1[239:260] / (shrout_1[239:260] * 1000.0)))

        self.assertAlmostEqual(row1["mom_12_1"], expected_mom, places=10)
        self.assertAlmostEqual(row1["rev_1m"], expected_rev, places=10)
        self.assertAlmostEqual(row1["vol_63d"], expected_vol, places=10)
        self.assertAlmostEqual(row1["beta_252d"], expected_beta, places=10)
        self.assertAlmostEqual(row1["turnover_21d"], expected_to, places=12)

        # Threshold checks on 10001 early dates
        # vol_63d: K >= 50 -> index 48 (49 obs) is NaN, index 49 (50 obs) is valid
        self.assertTrue(np.isnan(res.loc[(dates[48], 10001), "vol_63d"]))
        self.assertTrue(np.isfinite(res.loc[(dates[49], 10001), "vol_63d"]))
        # beta_252d: K >= 200 -> index 198 (199 obs) is NaN, index 199 (200 obs) is valid
        self.assertTrue(np.isnan(res.loc[(dates[198], 10001), "beta_252d"]))
        self.assertTrue(np.isfinite(res.loc[(dates[199], 10001), "beta_252d"]))
        # mom_12_1: min 200 valid days in t-251..t-21 -> index 219 (t-21=198 -> 199 obs) NaN, index 220 (t-21=199 -> 200 obs) valid
        self.assertTrue(np.isnan(res.loc[(dates[219], 10001), "mom_12_1"]))
        self.assertTrue(np.isfinite(res.loc[(dates[220], 10001), "mom_12_1"]))

        # Asset 10002 at t=259: missing 5 calendar days in last 21 -> only 16 valid (<18) -> rev_1m & turnover_21d NaN,
        # while vol_63d (58 >= 50) and beta_252d (247 >= 200) and mom_12_1 (231 >= 200) remain valid and exact!
        row2 = res.loc[(t_date, 10002)]
        self.assertTrue(np.isnan(row2["rev_1m"]))
        self.assertTrue(np.isnan(row2["turnover_21d"]))
        self.assertTrue(np.isfinite(row2["vol_63d"]))
        self.assertTrue(np.isfinite(row2["beta_252d"]))
        self.assertTrue(np.isfinite(row2["mom_12_1"]))

        # Verify paired OLS for 10002 beta_252d against exact numpy OLS on non-missing paired dates
        idx_252 = np.arange(8, 260)
        paired_mask = ~drop_mask_2[idx_252]
        x2 = vwretd[idx_252][paired_mask]
        y2 = rets_2[idx_252][paired_mask]
        expected_beta_2 = float(np.cov(y2, x2, ddof=1)[0, 1] / np.var(x2, ddof=1))
        self.assertAlmostEqual(row2["beta_252d"], expected_beta_2, places=10)

    def test_mad_winsorization_and_zero_mad_quantile_fallback(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=2)
        records = []

        # Date 0: MAD > 0. 9 stocks near [-2..2], 2 extreme outliers [-500, +500].
        vals_d0 = [-500.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 500.0]
        for i, v in enumerate(vals_d0):
            records.append({"date": dates[0], "permno": 1000 + i, "factor_x": v})

        # Date 1: MAD == 0 (>50% identical values at 0.0) -> must fall back to 1%/99% quantile clipping
        vals_d1 = [0.0] * 99 + [-100.0, 100.0]
        for i, v in enumerate(vals_d1):
            records.append({"date": dates[1], "permno": 1000 + i, "factor_x": v})

        df = pd.DataFrame(records).set_index(["date", "permno"])
        engine = CrossSectionalFeatureEngine()
        win = engine.winsorize_cross_section(df, factor_cols=["factor_x"])

        d0 = win.loc[dates[0], "factor_x"]
        # For [-500, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 500]: median = 0, MAD = 1.5
        # Bounds = +/- 5 * 1.4826 * 1.5 = +/- 11.1195
        self.assertAlmostEqual(float(d0.min()), -5.0 * 1.4826 * 1.5, places=8)
        self.assertAlmostEqual(float(d0.max()), 5.0 * 1.4826 * 1.5, places=8)
        self.assertAlmostEqual(float(d0.loc[1005]), 0.0, places=8)

        d1 = win.loc[dates[1], "factor_x"]
        # 1%/99% of 101 points where 99 are 0.0, 1 is -100, 1 is +100 => 1% = 0.0, 99% = 0.0
        self.assertAlmostEqual(float(d1.min()), 0.0, places=8)
        self.assertAlmostEqual(float(d1.max()), 0.0, places=8)

    def test_standardize_imputation_and_missingness_indicators(self) -> None:
        df, df_dsi = self._build_panel_and_dsi(n_permnos=25, n_days=270, seed=123)
        # Inject missing volume on a few rows to trigger missingness in turnover_21d
        df.loc[(df["permno"] == 10000) & (df["date"] >= df["date"].iloc[-25]), "vol"] = np.nan
        orig_copy = df.copy()

        engine = CrossSectionalFeatureEngine(df_dsi=df_dsi)
        panel = engine.generate_feature_panel(df)
        pd.testing.assert_frame_equal(df, orig_copy)

        for col in engine.RAW_FACTOR_COLS:
            z_col = f"{col}_z"
            m_col = f"{col}_missing"
            self.assertIn(z_col, panel.columns)
            self.assertIn(m_col, panel.columns)
            # Zero NaNs remain in z_col after z=0 imputation
            self.assertFalse(panel[z_col].isna().any())
            # Missingness indicator is strictly binary {0.0, 1.0} and matches raw NaN
            self.assertTrue(set(panel[m_col].unique()).issubset({0.0, 1.0}))
            pd.testing.assert_series_equal(
                panel[m_col], panel[col].isna().astype("float64"), check_names=False
            )
            # Wherever raw was missing, z_col must equal 0.0
            missing_rows = panel[m_col] == 1.0
            if missing_rows.any():
                self.assertTrue((panel.loc[missing_rows, z_col] == 0.0).all())

        # On mature dates (after day 252) with no missing values, non-missing Z-scores have mean ~ 0, std ~ 1
        last_date = panel["date"].max()
        last_cs = panel[panel["date"] == last_date]
        for col in ("mom_12_1", "rev_1m", "vol_63d", "beta_252d"):
            vals = last_cs[f"{col}_z"]
            self.assertAlmostEqual(float(vals.mean()), 0.0, places=6)
            self.assertAlmostEqual(float(vals.std(ddof=1)), 1.0, places=4)

        # Raw factors remain unclipped
        raw_only = engine.compute_raw_factors(df)
        for col in engine.RAW_FACTOR_COLS:
            pd.testing.assert_series_equal(panel[col], raw_only[col])

    def test_wipeout_and_validation_errors(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=25)
        df = pd.DataFrame(
            [
                {"date": dates[0], "permno": 10001, "ret_adj": -1.0, "prc": 1.0, "vol": 100.0, "shrout": 1000.0},
                *[
                    {"date": d, "permno": 10001, "ret_adj": 0.0, "prc": 1.0, "vol": 100.0, "shrout": 1000.0}
                    for d in dates[1:]
                ],
            ]
        )
        engine = CrossSectionalFeatureEngine()
        res = engine.compute_raw_factors(df)
        # Window covering t=0 (-1.0 wipeout) produces -1.0 for rev_1m at dates[20];
        # window dates[1..21] without wipeout produces 0.0
        self.assertAlmostEqual(float(res["rev_1m"].iloc[20]), -1.0, places=10)
        self.assertAlmostEqual(float(res["rev_1m"].iloc[21]), 0.0, places=10)

        with self.assertRaises(ValueError):
            CrossSectionalFeatureEngine(lower_q=0.95, upper_q=0.05)
        with self.assertRaises(ValueError):
            engine.compute_raw_factors(pd.DataFrame({"date": dates, "permno": 1}))


if __name__ == "__main__":
    unittest.main()
