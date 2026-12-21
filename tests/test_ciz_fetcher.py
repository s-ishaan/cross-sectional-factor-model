"""Tests for the CRSP CIZ download (src/data/ciz_fetcher.py)."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import main as cli_main
from src.data import ciz_fetcher as ciz
from src.data.delisting import CRSPDelistingAdjuster as DelistingAdjuster
from src.data.wrds_fetcher import WRDSFetcher
from src.pipeline import PipelineConfig


def _names(**over):
    row = dict(permno=1, secinfostartdt="2010-01-01", secinfoenddt="2030-12-31", sharetype="NS",
               securitytype="EQTY", securitysubtype="COM", usincflg="Y", issuertype="CORP",
               primaryexch="Q", conditionaltype="RW", tradingstatusflg="A", siccd=3571,
               cusip="X", ticker="T", issuernm="N", shareclass=None, permco=9)
    row.update(over)
    return pd.DataFrame([row])


class TestTranslations(unittest.TestCase):
    def test_common_stock_and_exchange(self) -> None:
        out = ciz.names_to_legacy(_names())
        self.assertEqual(out.loc[0, "shrcd"], 11)
        self.assertEqual(out.loc[0, "exchcd"], 3)
        for exch, code in (("N", 1), ("A", 2)):
            self.assertEqual(ciz.names_to_legacy(_names(primaryexch=exch)).loc[0, "exchcd"], code)

    def test_non_common_or_not_trading_is_excluded(self) -> None:
        for over in ({"sharetype": "AD"}, {"usincflg": "N"}, {"issuertype": "REIT"}, {"securitysubtype": "ETF"}):
            self.assertEqual(ciz.names_to_legacy(_names(**over)).loc[0, "shrcd"], 0, over)
        for over in ({"tradingstatusflg": "H"}, {"conditionaltype": "WI"}, {"primaryexch": "B"}):
            self.assertEqual(ciz.names_to_legacy(_names(**over)).loc[0, "exchcd"], 0, over)

    def test_delisting_codes(self) -> None:
        self.assertEqual(ciz.delisting_code("MER", None), 200)
        self.assertEqual(ciz.delisting_code("GEX", None), 300)
        self.assertEqual(ciz.delisting_code("GLI", "UNAV"), 400)
        self.assertEqual(ciz.delisting_code("GDR", "BKPY"), 574)
        self.assertEqual(ciz.delisting_code("GDR", "FING"), 584)
        self.assertEqual(ciz.delisting_code("GDR", "SOMETHING_NEW"), 599)
        self.assertEqual(ciz.delisting_code("ZZZ", None), 900)

    def test_shumway_set_is_preserved(self) -> None:
        shumway = DelistingAdjuster.SHUMWAY_DISTRESS_CODES
        for code in ciz.SHUMWAY_REASON_CODES.values():
            self.assertIn(code, shumway)
        for code in (200, 300, 400, ciz.OTHER_DROP_CODE, ciz.UNKNOWN_ACTION_CODE):
            self.assertNotIn(code, shumway)
            self.assertGreaterEqual(code, DelistingAdjuster.ACTIVE_CODE_THRESHOLD)

    def test_delists_shape(self) -> None:
        raw = pd.DataFrame({"permno": [5, 6], "delistingdt": ["2024-03-01", "2024-04-01"], "deldtprc": [1.0, 2.0],
                            "delnextdt": [None, None], "delret": [np.nan, 0.1], "delactiontype": ["GDR", "MER"],
                            "delstatustype": ["VCL", "FPAY"], "delreasontype": ["BKPY", None],
                            "delpaymenttype": ["PRCF", "CASH"]})
        out = ciz.delists_to_legacy(raw)
        self.assertEqual(list(out.columns), ["permno", "dlstdt", "dlstcd", "dlprc", "dlpdt", "dlret", "dlretx"])
        self.assertEqual(out["dlstcd"].tolist(), [574.0, 200.0])
        self.assertTrue(np.isnan(out.loc[0, "dlret"]))

    def test_index_pivot(self) -> None:
        raw = pd.DataFrame({"indno": [1000200, 1000201, 1000200, 1000201],
                            "dlycaldt": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
                            "dlytotret": [0.01, 0.02, 0.03, 0.04], "dlyprcret": [0.0, 0.0, 0.0, 0.0]})
        out = ciz.index_to_legacy(raw)
        self.assertEqual(list(out.columns), ["date", "vwretd", "vwretx", "ewretd", "ewretx"])
        self.assertEqual(out["vwretd"].tolist(), [0.01, 0.03])
        self.assertEqual(out["ewretd"].tolist(), [0.02, 0.04])

    def test_dsf_rename(self) -> None:
        raw = pd.DataFrame({"permno": [1], "dlycaldt": ["2024-01-02"], "dlyprc": [10.0], "dlyret": [0.01],
                            "dlyretx": [0.01], "dlyvol": [100.0], "shrout": [5.0], "dlycumfacpr": [1.0],
                            "dlycumfacshr": [1.0]})
        out = ciz.dsf_to_legacy(raw)
        self.assertEqual(list(out.columns), ["permno", "date", "prc", "ret", "retx", "vol", "shrout", "cfacpr", "cfacshr"])


class TestCacheGuard(unittest.TestCase):
    def test_formats_cannot_share_a_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"permno": [1]}).to_parquet(Path(tmp) / "crsp_dsf.parquet")  # an old SIZ folder
            with self.assertRaises(ValueError):
                ciz.CIZWRDSFetcher(output_dir=tmp)
        with tempfile.TemporaryDirectory() as tmp:
            ciz.CIZWRDSFetcher(output_dir=tmp)
            with self.assertRaises(ValueError):
                WRDSFetcher(output_dir=tmp)
            ciz.CIZWRDSFetcher(output_dir=tmp)  # same format again is fine


class TestProfileAndCli(unittest.TestCase):
    def test_v2_reads_ciz_and_v1_stays_siz(self) -> None:
        self.assertEqual(PipelineConfig.for_profile("v2").crsp_format, "ciz")
        self.assertEqual(PipelineConfig.for_profile("v1").crsp_format, "siz")
        with self.assertRaises(ValueError):
            PipelineConfig(crsp_format="xyz")

    def test_cli_flag(self) -> None:
        self.assertEqual(cli_main.parse_args(["--crsp-format", "ciz"]).crsp_format, "ciz")
        self.assertIsNone(cli_main.parse_args([]).crsp_format)


class TestFetchAllQueriesOnlyCiz(unittest.TestCase):
    def test_fetch_all(self) -> None:
        queries: list[str] = []
        opened: list[object] = []
        d = pd.to_datetime(["2024-01-02", "2024-01-03"])

        class FakeConnection:
            def __init__(self, **kw):
                opened.append(self)

            def raw_sql(self, query, date_cols=None):
                queries.append(query)
                if "stksecurityinfohist" in query and "dsf_v2" not in query:
                    return pd.concat([_names(), _names(permno=2, sharetype="AD")], ignore_index=True)
                if "stkdelists" in query:
                    return pd.DataFrame({"permno": [1], "delistingdt": [d[1]], "deldtprc": [1.0], "delnextdt": [pd.NaT],
                                         "delret": [np.nan], "delactiontype": ["GDR"], "delstatustype": ["VCL"],
                                         "delreasontype": ["BKPY"], "delpaymenttype": ["PRCF"]})
                if "inddlyseriesdata" in query:
                    return pd.DataFrame({"indno": [1000200, 1000201] * 2, "dlycaldt": np.repeat(d, 2),
                                         "dlytotret": [0.01, 0.02, 0.03, 0.04], "dlyprcret": [0.0] * 4})
                if "dsf_v2" in query:
                    return pd.DataFrame({"permno": [1, 1], "dlycaldt": d, "dlyprc": [10.0, 11.0], "dlyret": [0.0, 0.1],
                                         "dlyretx": [0.0, 0.1], "dlyvol": [1.0, 1.0], "shrout": [5.0, 5.0],
                                         "dlycumfacpr": [1.0, 1.0], "dlycumfacshr": [1.0, 1.0]})
                if "ff.factors_daily" in query:
                    return pd.DataFrame({"date": d, "rf": [0.0, 0.0], "mktrf": [0.0, 0.0], "smb": [0.0, 0.0],
                                         "hml": [0.0, 0.0], "umd": [0.0, 0.0]})
                raise AssertionError(f"unexpected query: {query}")

            def close(self):
                pass

        saved = sys.modules.get("wrds")
        sys.modules["wrds"] = types.SimpleNamespace(Connection=FakeConnection)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tables = ciz.CIZWRDSFetcher(output_dir=tmp).fetch_all(start_date="2024-01-01", end_date="2024-01-05")
                files = sorted(p.name for p in Path(tmp).glob("*.parquet"))
        finally:
            if saved is None:
                sys.modules.pop("wrds", None)
            else:
                sys.modules["wrds"] = saved
        legacy = ("crsp.dsf ", "crsp.dsf\n", "crsp.dsi", "crsp.dsedelist", "crsp.stocknames")
        for qtext in queries:
            for t in legacy:
                self.assertNotIn(t, qtext)
        self.assertEqual(len(opened), 1)
        self.assertIn("crsp_dsf.parquet", files)
        self.assertEqual(tables["dsedelist"]["dlstcd"].tolist(), [574.0])
        self.assertEqual(tables["stocknames"]["shrcd"].tolist(), [11.0, 0.0])
        self.assertEqual(tables["dsi"]["vwretd"].tolist(), [0.01, 0.03])


if __name__ == "__main__":
    unittest.main()
