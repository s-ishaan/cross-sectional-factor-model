"""
Unit tests for PointInTimeUniverse and WRDSFetcher using standard library unittest.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src.data import PointInTimeUniverse, WRDSFetcher


class TestPointInTimeUniverse(unittest.TestCase):
    """Test suite for annual reconstitution, eligibility filters, and PIT membership."""

    def setUp(self):
        """Construct synthetic CRSP daily and metadata dataframes."""
        dates = pd.date_range("2014-01-02", "2015-12-31", freq="B")

        records = []
        for d in dates:
            records.append({"permno": 10001, "date": d, "prc": 100.0, "ret": 0.001, "shrout": 10000.0})
            records.append({"permno": 10002, "date": d, "prc": 50.0, "ret": 0.0005, "shrout": 5000.0})
            p3 = 3.0 if d.year == 2014 and d.month == 12 else 10.0
            records.append({"permno": 10003, "date": d, "prc": p3, "ret": -0.01, "shrout": 8000.0})
            records.append({"permno": 10004, "date": d, "prc": 80.0, "ret": 0.002, "shrout": 4000.0})
            if d >= pd.Timestamp("2014-08-01"):
                records.append({"permno": 10005, "date": d, "prc": 40.0, "ret": 0.001, "shrout": 6000.0})
            if d <= pd.Timestamp("2015-06-30"):
                records.append({"permno": 10006, "date": d, "prc": 30.0, "ret": -0.002, "shrout": 3000.0})

        self.df_dsf = pd.DataFrame(records)

        self.df_stocknames = pd.DataFrame([
            {"permno": 10001, "namedt": pd.Timestamp("2010-01-01"), "nameenddt": pd.Timestamp("2020-12-31"), "shrcd": 11, "exchcd": 1, "siccd": 7372},
            {"permno": 10002, "namedt": pd.Timestamp("2010-01-01"), "nameenddt": pd.Timestamp("2020-12-31"), "shrcd": 11, "exchcd": 3, "siccd": 2834},
            {"permno": 10003, "namedt": pd.Timestamp("2010-01-01"), "nameenddt": pd.Timestamp("2020-12-31"), "shrcd": 10, "exchcd": 1, "siccd": 3571},
            {"permno": 10004, "namedt": pd.Timestamp("2010-01-01"), "nameenddt": pd.Timestamp("2020-12-31"), "shrcd": 11, "exchcd": 1, "siccd": 6798},
            {"permno": 10005, "namedt": pd.Timestamp("2014-08-01"), "nameenddt": pd.Timestamp("2020-12-31"), "shrcd": 11, "exchcd": 2, "siccd": 5000},
            {"permno": 10006, "namedt": pd.Timestamp("2010-01-01"), "nameenddt": pd.Timestamp("2015-06-30"), "shrcd": 11, "exchcd": 1, "siccd": 4000},
        ])

    def test_reconstitution_dates(self):
        engine = PointInTimeUniverse(self.df_dsf, self.df_stocknames, target_size=2)
        schedule = engine.get_reconstitution_dates()

        self.assertEqual(len(schedule), 1)
        recon_date, eff_start, eff_year = schedule[0]
        self.assertEqual(recon_date.year, 2014)
        self.assertEqual(recon_date.month, 12)
        self.assertEqual(eff_start.year, 2015)
        self.assertEqual(eff_start.month, 1)
        self.assertEqual(eff_year, 2015)

    def test_filters_applied_before_ranking(self):
        engine = PointInTimeUniverse(self.df_dsf, self.df_stocknames, min_history_days=200, target_size=5)
        schedule = engine.get_reconstitution_dates()
        recon_date, _, _ = schedule[0]

        eligible = engine.filter_eligible_securities(recon_date)
        eligible_permnos = set(eligible["permno"])

        self.assertIn(10001, eligible_permnos)
        self.assertIn(10002, eligible_permnos)
        self.assertIn(10006, eligible_permnos)
        self.assertNotIn(10003, eligible_permnos)
        self.assertNotIn(10004, eligible_permnos)
        self.assertNotIn(10005, eligible_permnos)

    def test_market_cap_ranking_tie_break_and_shrout_filter(self):
        dsf_mod = self.df_dsf.copy()
        # Give 10002 exact same market cap as 10001 (100 * 10000 = 50 * 20000)
        dsf_mod.loc[dsf_mod["permno"] == 10002, "shrout"] = 20000.0
        # Give 10006 non-positive shrout on recon date -> must be excluded
        dsf_mod.loc[(dsf_mod["permno"] == 10006) & (dsf_mod["date"].dt.month == 12), "shrout"] = 0.0

        engine = PointInTimeUniverse(dsf_mod, self.df_stocknames, min_history_days=200, target_size=3)
        constituents = engine.build_annual_constituents()
        self.assertEqual(constituents[2015], [10001, 10002])

    def test_deterministic_stocknames_sort_on_overlap(self):
        # Overlapping stocknames rows for 10001: older row is CEF (6720), newer row is operating (7372)
        names_overlap = pd.concat(
            [
                pd.DataFrame([{
                    "permno": 10001,
                    "namedt": pd.Timestamp("2010-01-01"),
                    "nameenddt": pd.Timestamp("2020-12-31"),
                    "shrcd": 11,
                    "exchcd": 1,
                    "siccd": 6720,
                }]),
                self.df_stocknames.iloc[[0]].assign(namedt=pd.Timestamp("2014-01-01")),
                self.df_stocknames.iloc[1:],
            ],
            ignore_index=True,
        )
        # Shuffle order so drop_duplicates without sort would pick the CEF row
        names_shuffled = names_overlap.iloc[::-1].reset_index(drop=True)
        engine = PointInTimeUniverse(self.df_dsf, names_shuffled, min_history_days=200, target_size=2)
        constituents = engine.build_annual_constituents()
        self.assertIn(10001, constituents[2015])

    def test_daily_membership_and_delisting_drop(self):
        engine = PointInTimeUniverse(self.df_dsf, self.df_stocknames, min_history_days=200, target_size=3)
        daily_mem = engine.get_daily_membership(start_year=2015, end_year=2015)

        self.assertFalse(daily_mem.empty)
        jan_date = pd.Timestamp("2015-01-05")
        self.assertIn(jan_date, daily_mem.index.get_level_values("date"))
        self.assertEqual(set(daily_mem.loc[jan_date].index), {10001, 10002, 10006})

        aug_date = pd.Timestamp("2015-08-03")
        self.assertIn(aug_date, daily_mem.index.get_level_values("date"))
        self.assertEqual(set(daily_mem.loc[aug_date].index), {10001, 10002})

    def test_raises_instead_of_silent_fallback(self):
        with self.assertRaises(ValueError):
            PointInTimeUniverse(pd.DataFrame(), self.df_stocknames)
        with self.assertRaises(ValueError):
            PointInTimeUniverse(self.df_dsf.drop(columns=["shrout"]), self.df_stocknames)

        # Single-year data has no Dec -> Jan transition -> build_annual_constituents must raise
        dsf_2014 = self.df_dsf[self.df_dsf["date"].dt.year == 2014].copy()
        engine = PointInTimeUniverse(dsf_2014, self.df_stocknames, min_history_days=200)
        with self.assertRaises(ValueError):
            engine.build_annual_constituents()
        with self.assertRaises(ValueError):
            engine.get_daily_membership()


class TestWRDSFetcher(unittest.TestCase):
    """Tests for WRDSFetcher wiring including ff.factors_daily.rf and crsp.dsi.vwretd."""

    def test_fetch_ff_factors_and_dsi_wiring(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_conn = MagicMock()

            def fake_raw_sql(query, date_cols=None):
                if "FROM ff.factors_daily" in query:
                    return pd.DataFrame({
                        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                        "rf": [0.00006, 0.00006],
                    })
                if "FROM crsp.dsi" in query:
                    return pd.DataFrame({
                        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                        "vwretd": [0.008, -0.004],
                        "vwretx": [0.008, -0.004],
                        "ewretd": [0.005, -0.002],
                        "ewretx": [0.005, -0.002],
                    })
                if "FROM crsp.dsedelist" in query:
                    return pd.DataFrame({
                        "permno": [10001],
                        "dlstdt": pd.to_datetime(["2020-01-03"]),
                        "dlstcd": [500],
                        "dlprc": [1.0],
                        "dlpdt": pd.to_datetime(["2020-01-03"]),
                        "dlret": [-0.3],
                        "dlretx": [-0.3],
                    })
                if "FROM crsp.dsf" in query:
                    return pd.DataFrame({
                        "permno": [10001, 10001],
                        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                        "prc": [50.0, 50.5],
                        "ret": [0.01, 0.01],
                        "retx": [0.01, 0.01],
                        "vol": [1000.0, 1200.0],
                        "shrout": [5000.0, 5000.0],
                        "cfacpr": [1.0, 1.0],
                        "cfacshr": [1.0, 1.0],
                    })
                return pd.DataFrame({
                    "permno": [10001],
                    "namedt": pd.to_datetime(["2010-01-01"]),
                    "nameenddt": pd.to_datetime(["2024-12-31"]),
                    "shrcd": [11],
                    "exchcd": [1],
                    "siccd": [7372],
                })

            mock_conn.raw_sql.side_effect = fake_raw_sql
            fetcher = WRDSFetcher(output_dir=tmpdir, wrds_username="test_user")
            with patch.object(fetcher, "_get_connection", return_value=mock_conn):
                tables = fetcher.fetch_all(start_date="2020-01-02", end_date="2020-01-03")

            self.assertIn("ff_factors", tables)
            self.assertIn("dsi", tables)
            self.assertEqual(list(tables["ff_factors"].columns), ["date", "rf"])
            self.assertIn("vwretd", tables["dsi"].columns)
            self.assertTrue((Path(tmpdir) / "ff_factors_daily.parquet").exists())
            self.assertTrue((Path(tmpdir) / "crsp_dsi.parquet").exists())


if __name__ == "__main__":
    unittest.main()
