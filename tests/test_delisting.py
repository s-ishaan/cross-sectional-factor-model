"""
Unit tests for CRSPDelistingAdjuster using standard library unittest.
"""

import unittest

import numpy as np
import pandas as pd

from src.data import CRSPDelistingAdjuster
from src.data.delisting import CRSPDelistingAdjuster as DirectCRSPDelistingAdjuster


class TestCRSPDelistingAdjuster(unittest.TestCase):
    """Test suite for CRSP delisting imputation, UNRESOLVED audit log, and sensitivity toggles."""

    def setUp(self) -> None:
        self.df_stocknames = pd.DataFrame(
            [
                {
                    "permno": 10001,
                    "namedt": pd.Timestamp("2010-01-01"),
                    "nameenddt": pd.Timestamp("2020-12-31"),
                    "shrcd": 11,
                    "exchcd": 1,  # NYSE
                    "siccd": 7372,
                },
                {
                    "permno": 10002,
                    "namedt": pd.Timestamp("2010-01-01"),
                    "nameenddt": pd.Timestamp("2015-05-15"),
                    "shrcd": 11,
                    "exchcd": 3,  # NASDAQ
                    "siccd": 3571,
                },
                {
                    "permno": 10003,
                    "namedt": pd.Timestamp("2010-01-01"),
                    "nameenddt": pd.Timestamp("2015-05-15"),
                    "shrcd": 10,
                    "exchcd": 2,  # AMEX
                    "siccd": 2834,
                },
                {
                    "permno": 10004,
                    "namedt": pd.Timestamp("2010-01-01"),
                    "nameenddt": pd.Timestamp("2020-12-31"),
                    "shrcd": 11,
                    "exchcd": 3,  # NASDAQ
                    "siccd": 2834,
                },
            ]
        )

    def test_package_export_and_defaults(self) -> None:
        self.assertIs(CRSPDelistingAdjuster, DirectCRSPDelistingAdjuster)
        adj = CRSPDelistingAdjuster()
        self.assertTrue(adj.exchange_sensitive)
        self.assertEqual(adj.sensitivity, "shumway")
        expected_codes = {500, 520, *range(551, 575), 580, 584}
        self.assertEqual(set(adj.SHUMWAY_DISTRESS_CODES), expected_codes)

    def test_compounding_when_both_ret_and_dlret_exist(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-14"), "ret": 0.02},
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": 0.05},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": -0.20}
            ]
        )

        adjuster = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames)
        result = adjuster.apply_delisting_returns(df_dsf, df_dsedelist)

        day1 = result.loc[result["date"] == pd.Timestamp("2015-05-14")].iloc[0]
        self.assertFalse(bool(day1["is_delisting_day"]))
        self.assertAlmostEqual(day1["ret_adj"], 0.02, places=8)

        day2 = result.loc[result["date"] == pd.Timestamp("2015-05-15")].iloc[0]
        self.assertTrue(bool(day2["is_delisting_day"]))
        self.assertEqual(day2["delist_status"], "OBSERVED")
        self.assertFalse(bool(day2["is_unresolved"]))
        self.assertAlmostEqual(day2["ret_adj"], -0.16, places=8)

    def test_fallback_when_ret_is_nan_on_delisting_date(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-14"), "ret": -0.03},
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": np.nan},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [{"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 574, "dlret": -0.42}]
        )

        adjuster = CRSPDelistingAdjuster(df_dsf, df_dsedelist, df_stocknames=self.df_stocknames)
        result = adjuster.apply_delisting_returns()

        day2 = result.loc[result["date"] == pd.Timestamp("2015-05-15")].iloc[0]
        self.assertTrue(bool(day2["is_delisting_day"]))
        self.assertAlmostEqual(day2["ret_adj"], -0.42, places=8)

    def test_strict_shumway_codes_and_unresolved_audit_log(self) -> None:
        df_dsedelist = pd.DataFrame(
            [
                # Eligible Shumway codes with missing dlret:
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": np.nan},  # NYSE -> -0.30
                {"permno": 10002, "dlstdt": pd.Timestamp("2015-05-18"), "dlstcd": 580, "dlret": np.nan},  # NASDAQ -> -0.55 (backward asof > nameenddt)
                {"permno": 10003, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 551, "dlret": np.nan},  # AMEX -> -0.30
                # Non-Shumway 500-series codes outside {500, 520, 551-574, 580, 584} -> UNRESOLVED, dlret=0.0
                {"permno": 10004, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 550, "dlret": np.nan},
                {"permno": 10004, "dlstdt": pd.Timestamp("2015-05-16"), "dlstcd": 575, "dlret": np.nan},
                {"permno": 10004, "dlstdt": pd.Timestamp("2015-05-17"), "dlstcd": 591, "dlret": np.nan},
                # Mergers 200-299 missing dlret -> UNRESOLVED, dlret=0.0
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-19"), "dlstcd": 200, "dlret": np.nan},
                {"permno": 10003, "dlstdt": pd.Timestamp("2015-05-19"), "dlstcd": 231, "dlret": np.nan},
                # Observed dlret on Shumway code must NOT be overwritten
                {"permno": 10002, "dlstdt": pd.Timestamp("2015-05-19"), "dlstcd": 584, "dlret": -0.12},
            ]
        )

        adjuster = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames)
        cleaned = adjuster.clean_delisting_returns(df_dsedelist)

        # Shumway codes
        r_10001_500 = cleaned[(cleaned["permno"] == 10001) & (cleaned["dlstcd"] == 500)].iloc[0]
        self.assertAlmostEqual(r_10001_500["dlret"], -0.30, places=8)
        self.assertEqual(r_10001_500["delist_status"], "SHUMWAY_IMPUTED")
        self.assertFalse(bool(r_10001_500["is_unresolved"]))

        r_10002_580 = cleaned[(cleaned["permno"] == 10002) & (cleaned["dlstcd"] == 580)].iloc[0]
        self.assertAlmostEqual(r_10002_580["dlret"], -0.55, places=8)
        self.assertEqual(r_10002_580["delist_status"], "SHUMWAY_IMPUTED")

        r_10003_551 = cleaned[(cleaned["permno"] == 10003) & (cleaned["dlstcd"] == 551)].iloc[0]
        self.assertAlmostEqual(r_10003_551["dlret"], -0.30, places=8)

        # Observed dlret preserved
        r_10002_584 = cleaned[(cleaned["permno"] == 10002) & (cleaned["dlstcd"] == 584)].iloc[0]
        self.assertAlmostEqual(r_10002_584["dlret"], -0.12, places=8)
        self.assertEqual(r_10002_584["delist_status"], "OBSERVED")

        # Non-Shumway 500s and mergers 200-299 -> UNRESOLVED, numeric dlret=0.0
        unresolved_rows = cleaned[cleaned["is_unresolved"]]
        self.assertEqual(set(unresolved_rows["dlstcd"].astype(int)), {200, 231, 550, 575, 591})
        self.assertTrue((unresolved_rows["delist_status"] == "UNRESOLVED").all())
        self.assertTrue((unresolved_rows["dlret"] == 0.0).all())

        audit = adjuster.get_unresolved_audit_log()
        self.assertEqual(len(audit), 5)
        self.assertEqual(set(audit["dlstcd"].astype(int)), {200, 231, 550, 575, 591})
        self.assertTrue(audit["raw_dlret"].isna().all())

    def test_unresolved_mergers_compound_without_nan_propagation(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-14"), "ret": 0.01},
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": 0.03},
                {"permno": 10002, "date": pd.Timestamp("2015-05-15"), "ret": np.nan},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 200, "dlret": np.nan},
                {"permno": 10002, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 241, "dlret": np.nan},
            ]
        )

        adjuster = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames)
        result = adjuster.apply_delisting_returns(df_dsf, df_dsedelist)

        r1 = result[(result["permno"] == 10001) & (result["date"] == pd.Timestamp("2015-05-15"))].iloc[0]
        self.assertTrue(bool(r1["is_delisting_day"]))
        self.assertTrue(bool(r1["is_unresolved"]))
        self.assertEqual(r1["delist_status"], "UNRESOLVED")
        self.assertAlmostEqual(r1["dlret"], 0.0, places=8)
        self.assertAlmostEqual(r1["ret_adj"], 0.03, places=8)

        r2 = result[(result["permno"] == 10002) & (result["date"] == pd.Timestamp("2015-05-15"))].iloc[0]
        self.assertTrue(bool(r2["is_unresolved"]))
        self.assertAlmostEqual(r2["dlret"], 0.0, places=8)
        self.assertAlmostEqual(r2["ret_adj"], 0.0, places=8)
        self.assertEqual(len(adjuster.get_unresolved_audit_log()), 2)

    def test_pessimistic_and_optimistic_sensitivity_toggles(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": 0.05},
                {"permno": 10002, "date": pd.Timestamp("2015-05-15"), "ret": 0.02},
                {"permno": 10003, "date": pd.Timestamp("2015-05-15"), "ret": 0.04},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": np.nan},
                {"permno": 10002, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 200, "dlret": np.nan},
                {"permno": 10003, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": -0.25},
            ]
        )

        # -100% pessimistic sensitivity
        pess = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames, sensitivity="-100%")
        res_pess = pess.apply_delisting_returns(df_dsf, df_dsedelist).set_index("permno")
        self.assertAlmostEqual(res_pess.loc[10001, "dlret"], -1.0, places=8)
        self.assertAlmostEqual(res_pess.loc[10001, "ret_adj"], -1.0, places=8)
        self.assertAlmostEqual(res_pess.loc[10002, "dlret"], -1.0, places=8)
        self.assertAlmostEqual(res_pess.loc[10003, "dlret"], -0.25, places=8)  # observed untouched

        # 0% optimistic sensitivity
        opt = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames, sensitivity="0%")
        res_opt = opt.apply_delisting_returns(df_dsf, df_dsedelist).set_index("permno")
        self.assertAlmostEqual(res_opt.loc[10001, "dlret"], 0.0, places=8)
        self.assertAlmostEqual(res_opt.loc[10001, "ret_adj"], 0.05, places=8)
        self.assertAlmostEqual(res_opt.loc[10002, "dlret"], 0.0, places=8)
        self.assertAlmostEqual(res_opt.loc[10003, "dlret"], -0.25, places=8)

        with self.assertRaises(ValueError):
            CRSPDelistingAdjuster(sensitivity="invalid_mode")

    def test_off_market_and_post_trading_date_alignment(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-14"), "ret": 0.01},
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": -0.10},
                {"permno": 10002, "date": pd.Timestamp("2015-05-13"), "ret": 0.02},
                {"permno": 10002, "date": pd.Timestamp("2015-05-14"), "ret": -0.05},
                {"permno": 10003, "date": pd.Timestamp("2015-05-15"), "ret": 0.005},
                {"permno": 10003, "date": pd.Timestamp("2015-05-18"), "ret": 0.005},
                {"permno": 10003, "date": pd.Timestamp("2015-05-19"), "ret": 0.005},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-16"), "dlstcd": 500, "dlret": np.nan},
                {"permno": 10002, "dlstdt": pd.Timestamp("2015-06-01"), "dlstcd": 520, "dlret": np.nan},
            ]
        )

        adjuster = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames, exchange_sensitive=True)
        result = adjuster.apply_delisting_returns(df_dsf, df_dsedelist)
        self.assertEqual(len(result), len(df_dsf))

        r1 = result[(result["permno"] == 10001) & (result["date"] == pd.Timestamp("2015-05-15"))].iloc[0]
        self.assertAlmostEqual(r1["ret_adj"], -0.37, places=8)

        r2 = result[(result["permno"] == 10002) & (result["date"] == pd.Timestamp("2015-05-14"))].iloc[0]
        self.assertAlmostEqual(r2["ret_adj"], -0.5725, places=8)

        self.assertFalse(bool(result.loc[result["permno"] == 10003, "is_delisting_day"].any()))

    def test_duplicate_and_multiple_delisting_records_edge_cases(self) -> None:
        df_dsf = pd.DataFrame(
            [
                {"permno": 10001, "date": pd.Timestamp("2015-05-14"), "ret": 0.01, "retx": 0.01},
                {"permno": 10001, "date": pd.Timestamp("2015-05-15"), "ret": -0.10, "retx": -0.10},
                {"permno": 10003, "date": pd.Timestamp("2015-05-15"), "ret": 0.02, "retx": 0.02},
            ]
        )
        df_dsedelist = pd.DataFrame(
            [
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": np.nan, "dlretx": np.nan},
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 500, "dlret": -0.25, "dlretx": -0.25},
                {"permno": 10001, "dlstdt": pd.Timestamp("2015-05-20"), "dlstcd": 574, "dlret": -0.50, "dlretx": -0.50},
                {"permno": 10003, "dlstdt": pd.Timestamp("2015-05-15"), "dlstcd": 100, "dlret": np.nan, "dlretx": np.nan},
            ]
        )

        dsf_orig = df_dsf.copy()
        delist_orig = df_dsedelist.copy()

        adjuster = CRSPDelistingAdjuster(df_stocknames=self.df_stocknames)
        result = adjuster.apply_delisting_returns(df_dsf, df_dsedelist)

        pd.testing.assert_frame_equal(df_dsf, dsf_orig)
        pd.testing.assert_frame_equal(df_dsedelist, delist_orig)
        self.assertEqual(len(result), len(df_dsf))

        r1 = result[(result["permno"] == 10001) & (result["date"] == pd.Timestamp("2015-05-15"))].iloc[0]
        self.assertAlmostEqual(r1["ret_adj"], -0.55, places=8)
        self.assertAlmostEqual(r1["retx_adj"], -0.55, places=8)

        r3 = result[result["permno"] == 10003].iloc[0]
        self.assertFalse(bool(r3["is_delisting_day"]))
        self.assertAlmostEqual(r3["ret_adj"], 0.02, places=8)

    def test_empty_inputs_and_missing_required_columns(self) -> None:
        adjuster = CRSPDelistingAdjuster()
        empty_dsf = pd.DataFrame(columns=["permno", "date", "ret"])
        empty_delist = pd.DataFrame(columns=["permno", "dlstdt", "dlstcd", "dlret"])
        res = adjuster.apply_delisting_returns(empty_dsf, empty_delist)
        self.assertTrue(res.empty)
        self.assertIn("ret_adj", res.columns)
        self.assertIn("is_unresolved", res.columns)

        with self.assertRaises(ValueError):
            adjuster.clean_delisting_returns(pd.DataFrame({"permno": [1]}))
        with self.assertRaises(ValueError):
            adjuster.apply_delisting_returns(pd.DataFrame({"permno": [1]}), empty_delist)


if __name__ == "__main__":
    unittest.main()
