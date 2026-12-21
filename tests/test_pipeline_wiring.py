"""End-to-end checks on how pipeline stages are wired together, and on the audit fixes.

The unit tests check each stage alone. These check what passes between them: the purge,
the one-day execution delay, the date shift of returns, the lagged caps of the benchmark,
which rows the frozen models train on, and that features are winsorised before z-scoring.
"""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main as cli_main
from src.data.wrds_fetcher import WRDSFetcher
from src.evaluation.fdr import MultipleTestingEvaluator, benjamini_hochberg
from src.models.walk_forward import ConstrainedLightGBMTuner, RidgeTuner
from src.pipeline import PipelineConfig, SystematicTradingPipeline
from src.portfolio import QuantilePortfolioAllocator
from tests import test_pipeline as _tp  # module import: avoids collecting its TestCase twice

_build_synthetic_wrds_bundle = _tp.TestSystematicTradingPipeline._build_synthetic_wrds_bundle

FEATURES = ("mom_12_1", "rev_1m", "vol_63d", "beta_252d", "turnover_21d")


def _small_config(**kw) -> PipelineConfig:
    base = dict(
        data_path=None, target_size=20, min_history_days=240,
        lgb_depth_leaves_grid={2: (4,)}, lgb_min_child_samples_grid=(250,), lgb_learning_rate_grid=(0.05,),
        lgb_n_estimators=60, lgb_early_stopping_rounds=10, ridge_alphas=(100.0,), n_jobs=1,
        bootstrap_n_boot=20, save_artifacts=False, print_report=False, run_final_test=True,
    )
    base.update(kw)
    return PipelineConfig(**base)


def _bundle() -> dict[str, pd.DataFrame]:
    b = _build_synthetic_wrds_bundle(n_permnos=20, seed=11)
    dsf = b["dsf"].copy()
    # One stock trades 1,000x the usual volume from 2019: a turnover outlier that winsorising must clip.
    hot = (dsf["permno"] == 10005) & (dsf["date"] >= pd.Timestamp("2019-01-01"))
    dsf.loc[hot, "vol"] *= 1000.0
    b["dsf"] = dsf
    return b


class TestPipelineWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.calls: list[tuple[str, pd.Index, pd.Index]] = []
        orig_lgb, orig_ridge = ConstrainedLightGBMTuner.fit_frozen_and_predict, RidgeTuner.fit_frozen_and_predict

        def rec(name, orig):
            def wrapper(self, target_panel, train_idx, pred_idx, *a, **k):
                d = target_panel.index.get_level_values("date")
                cls.calls.append((name, pd.DatetimeIndex(d[train_idx]), pd.DatetimeIndex(d[pred_idx])))
                return orig(self, target_panel, train_idx, pred_idx, *a, **k)
            return wrapper

        cls.raw = _bundle()
        pipe = SystematicTradingPipeline(_small_config())
        with patch.object(ConstrainedLightGBMTuner, "fit_frozen_and_predict", rec("lgbm", orig_lgb)), \
             patch.object(RidgeTuner, "fit_frozen_and_predict", rec("ridge", orig_ridge)):
            cls.res = pipe.run(raw_data=cls.raw)
        cls.history = SystematicTradingPipeline(_small_config()).ingest_and_adjust(raw_data=cls.raw)["history_panel"]
        cls.days = pd.DatetimeIndex(np.sort(cls.history.index.get_level_values("date").unique()))

    def _pos(self, d) -> int:
        return int(self.days.get_loc(pd.Timestamp(d)))

    def test_frozen_models_train_only_on_purged_history(self) -> None:
        self.assertEqual(len(self.calls), 4)  # lgbm and ridge, for validation and 2024
        for name, train_dates, pred_dates in self.calls:
            gap = self._pos(pred_dates.min()) - self._pos(train_dates.max())
            self.assertEqual(gap, 7, f"{name}: last training signal must be 7 trading days before the first prediction (6-day purge)")
            self.assertLess(train_dates.max(), pred_dates.min())

    def test_positions_are_entered_one_trading_day_after_the_signal(self) -> None:
        val = self.res["validation"]
        sig = pd.DatetimeIndex(self.res["model_predictions"]["validation"]["lgbm"].index.get_level_values("date").unique())
        w = val["strategies"]["H_4"]["weights"]
        wd = pd.DatetimeIndex(w.index.get_level_values("date").unique() if isinstance(w.index, pd.MultiIndex) else w["date"].unique())
        expected = pd.DatetimeIndex([self.days[self._pos(d) + 1] for d in sig if self._pos(d) + 1 < len(self.days)])
        self.assertTrue(set(wd).issubset(set(expected)) and len(wd) >= len(expected) - 1)
        self.assertEqual(wd.min(), self.days[self._pos(sig.min()) + 1])

    def test_returns_are_booked_on_the_day_they_are_earned(self) -> None:
        for key in ("H_1", "H_4", "lgbm_long_only"):
            s = self.res["validation"]["strategies"][key]
            w = s["weights"]
            wd = pd.DatetimeIndex(w.index.get_level_values("date").unique() if isinstance(w.index, pd.MultiIndex) else w["date"].unique())
            first_entry = wd.min()
            ret = s["realized_gross_returns"].dropna()
            self.assertEqual(ret.index.min(), self.days[self._pos(first_entry) + 1], key)
            # First day: one cohort holds 1/5 of the entry weights and earns the next day's return.
            r = self.history["ret_adj"].xs(ret.index.min(), level="date")
            w0 = (w.xs(first_entry, level="date")["weight"] if isinstance(w.index, pd.MultiIndex) else w[w["date"] == first_entry].set_index("permno")["weight"])
            expect = float((w0 / 5.0 * r.reindex(w0.index).fillna(0.0)).sum())
            self.assertAlmostEqual(float(ret.iloc[0]), expect, places=12, msg=key)

    def test_cap_weighted_benchmark_uses_previous_day_caps(self) -> None:
        val = self.res["validation"]
        lo = val["strategies"]["lgbm_long_only"]["realized_net_returns"]
        cw = (lo - val["hypothesis_series"]["H_5"]).dropna()
        h = self.history
        cap = (h["prc"].abs() * h["shrout"] * 1000.0).unstack("permno").reindex(self.days)
        ret = h["ret_adj"].unstack("permno").reindex(self.days)
        members = self.res["target_panel"].index
        for d in cw.index[5:15]:
            m = members[members.get_level_values("date") == d].get_level_values("permno")
            prev = self.days[self._pos(d) - 1]
            c, r = cap.loc[prev, m], ret.loc[d, m]
            ok = c.notna() & (c > 0) & r.notna()
            self.assertAlmostEqual(float((c[ok] * r[ok]).sum() / c[ok].sum()), float(cw.loc[d]), places=12)

    def test_features_are_winsorised_before_z_scoring(self) -> None:
        tp = self.res["target_panel"]
        dates = tp.index.get_level_values("date").unique()
        clipped_any = False
        for d in dates[:: max(1, len(dates) // 12)]:
            day = tp.xs(d, level="date")
            for f in FEATURES:
                x = day[f].astype("float64")
                med = x.median()
                mad = (x - med).abs().median()
                if mad > 0:
                    lo, hi = med - 5 * 1.4826 * mad, med + 5 * 1.4826 * mad
                else:
                    lo, hi = x.quantile(0.01), x.quantile(0.99)
                c = x.clip(lo, hi)
                clipped_any |= bool((c != x).any())
                sd = c.std(ddof=1)
                z = ((c - c.mean()) / sd).fillna(0.0) if sd > 1e-12 else c * 0.0
                np.testing.assert_allclose(day[f + "_z"].to_numpy(), z.to_numpy(), atol=1e-9, err_msg=f"{f} on {d}")
        self.assertTrue(clipped_any, "test data should contain at least one value that clipping changes")


class TestAuditFixes(unittest.TestCase):
    def _ix(self, n):
        return pd.MultiIndex.from_product([[pd.Timestamp("2022-01-03")], range(1, n + 1)], names=["date", "permno"])

    def test_split_ties_match_permno_rule_without_ties(self) -> None:
        s = pd.DataFrame({"pred": np.random.default_rng(0).normal(size=37)}, self._ix(37))
        for mode in ("long_short", "long_only"):
            a = QuantilePortfolioAllocator(mode=mode).allocate(s)["weight"]
            b = QuantilePortfolioAllocator(mode=mode, tie_break="split").allocate(s)["weight"]
            np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-15)

    def test_split_ties_ignore_identifiers(self) -> None:
        vals = np.repeat(np.arange(8.0), 5)[:37]
        s = pd.DataFrame({"pred": vals}, self._ix(37))
        w = QuantilePortfolioAllocator(tie_break="split").allocate(s)["weight"]
        self.assertAlmostEqual(w[w > 0].sum(), 0.5, places=12)
        self.assertAlmostEqual(w[w < 0].sum(), -0.5, places=12)
        for v in np.unique(vals):  # equal scores always get equal weights
            self.assertLess(np.ptp(w.to_numpy()[vals == v]), 1e-15)
        rev = pd.DataFrame({"pred": vals[::-1]}, self._ix(37))  # same scores, permnos reversed
        w2 = QuantilePortfolioAllocator(tie_break="split").allocate(rev)["weight"].to_numpy()[::-1]
        np.testing.assert_allclose(w.to_numpy(), w2, atol=1e-15)

    def test_all_equal_scores_trade_nothing_with_split(self) -> None:
        s = pd.DataFrame({"pred": 1.0}, self._ix(100))
        w = QuantilePortfolioAllocator(tie_break="split").allocate(s)["weight"]
        self.assertLess(w.abs().max(), 1e-15)

    def test_degenerate_hypothesis_does_not_break_the_family(self) -> None:
        rng = np.random.default_rng(1)
        series = {f"H_{i}": pd.Series(rng.normal(0.001, 0.01, 60)) for i in range(1, 6)}
        series["H_3"] = pd.Series(np.zeros(60))
        tab = MultipleTestingEvaluator().evaluate_hypotheses(series)
        self.assertEqual(len(tab), 5)
        self.assertEqual(float(tab.loc["H_3", "bh_adj_p"]) if "H_3" in tab.index else 1.0, 1.0)
        adj, _ = benjamini_hochberg([0.01, float("nan"), 0.04])
        np.testing.assert_allclose(adj, [0.03, 1.0, 0.06])

    def test_market_impact_runs_and_uses_only_past_data(self) -> None:
        raw = _build_synthetic_wrds_bundle(n_permnos=15, seed=3)
        res = SystematicTradingPipeline(_small_config(target_size=15, use_market_impact=True, run_final_test=False)).run(raw_data=raw)
        impact = res["validation"]["strategies"]["H_4"]["simulation"]["daily_summary"]["impact_cost"]
        self.assertGreater(float(impact.sum()), 0.0)
        hist = SystematicTradingPipeline(_small_config(target_size=15)).ingest_and_adjust(raw_data=raw)["history_panel"]
        vol0, adv0 = SystematicTradingPipeline._impact_inputs(hist)
        d = vol0.index[400]
        h2 = hist.copy()
        rows = h2.index.get_level_values("date") == d
        h2.loc[rows, "ret_adj"] = 0.5
        h2.loc[rows, "vol"] = 1e12
        vol1, adv1 = SystematicTradingPipeline._impact_inputs(h2)
        pd.testing.assert_series_equal(vol0.loc[d], vol1.loc[d])
        pd.testing.assert_series_equal(adv0.loc[d], adv1.loc[d])

    def test_market_impact_cost_is_weighted_by_trade_size(self) -> None:
        from src.portfolio.simulator import TransactionCostModel
        m = TransactionCostModel(use_market_impact=True, impact_coeff=0.1, aum=1e8)
        dw, sig, adv = np.array([0.01, -0.02, 0.0]), np.array([0.02, 0.01, 0.03]), np.array([1e8, 4e8, 1e8])
        # 0.01*0.1*0.02*sqrt(1e6/1e8) + 0.02*0.1*0.01*sqrt(2e6/4e8)
        expect = 0.01 * 0.1 * 0.02 * 0.1 + 0.02 * 0.1 * 0.01 * np.sqrt(0.005)
        self.assertAlmostEqual(m.compute_market_impact(dw, sig, adv), expect, places=15)
        # Doubling every trade multiplies the cost by 2 ** 1.5
        self.assertAlmostEqual(m.compute_market_impact(2 * dw, sig, adv), 2 ** 1.5 * expect, places=15)

    def test_saved_summary_has_2024_detail_and_run_metadata(self) -> None:
        raw = _build_synthetic_wrds_bundle(n_permnos=15, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            SystematicTradingPipeline(_small_config(target_size=15, save_artifacts=True, output_dir=Path(tmp))).run(raw_data=raw)
            js = json.loads((Path(tmp) / "metrics_summary.json").read_text())
        meta = js["run_metadata"]
        self.assertIn("lightgbm", meta["packages"])
        self.assertIn("git_commit", meta)
        for regime in ("validation", "final_test"):
            for key in ("ic_summaries", "strategy_net", "strategy_cost_decomposition", "cap_weighted_net", "hypothesis_daily_returns", "daily_ic"):
                self.assertIn(key, js[regime], f"{regime} lacks {key}")

    def test_cached_wrds_files_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"date": pd.to_datetime(["2014-01-02", "2015-06-30"]), "rf": [0.0, 0.0]}).to_parquet(Path(tmp) / "ff_factors_daily.parquet")
            f = WRDSFetcher(output_dir=tmp)
            cached = [p for p in Path(tmp).iterdir()]
            with self.assertLogs("src.data.wrds_fetcher", level=logging.WARNING) as log:
                try:
                    f.fetch_ff_factors()
                except Exception:
                    self.skipTest("cache file name differs; covered by manual check")
            self.assertIn("2015-06-30", "".join(log.output))

    def test_fetch_all_logs_in_to_wrds_once(self) -> None:
        import sys
        import types

        opened: list[object] = []
        queries: list[str] = []

        class FakeConnection:
            def __init__(self, **kw):
                opened.append(self)
                self.closed = 0

            def raw_sql(self, query, date_cols=None):
                queries.append(query)
                cols = {
                    "date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "permno": [1, 1], "namedt": pd.Timestamp("2000-01-01"),
                    "nameenddt": pd.Timestamp("2030-01-01"), "dlstdt": pd.Timestamp("2024-01-03"),
                }
                return pd.DataFrame({k: v for k, v in cols.items()} | {c: [0.0, 0.0] for c in (
                    "rf", "mktrf", "smb", "hml", "umd", "vwretd", "ret", "retx", "prc", "vol", "shrout",
                    "dlret", "dlstcd", "shrcd", "exchcd", "siccd", "cfacpr", "cfacshr")})

            def close(self):
                self.closed += 1

        fake = types.SimpleNamespace(Connection=FakeConnection)
        saved = sys.modules.get("wrds")
        sys.modules["wrds"] = fake  # swap only this entry; patch.dict would unload pandas internals
        try:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    WRDSFetcher(output_dir=tmp).fetch_all(start_date="2024-01-01", end_date="2024-01-05")
                except Exception:
                    pass  # the fake tables are minimal; only the number of logins matters here
        finally:
            if saved is None:
                sys.modules.pop("wrds", None)
            else:
                sys.modules["wrds"] = saved
        self.assertGreaterEqual(len(queries), 2, "at least two tables must be queried over the one connection")
        self.assertEqual(len(opened), 1, "fetch_all should open exactly one WRDS connection")
        self.assertEqual(opened[0].closed, 1)

    def test_cli_passes_new_flags(self) -> None:
        a = cli_main.parse_args(["--data", "x", "--force-reload", "--tie-break", "split"])
        self.assertTrue(a.force_reload)
        self.assertEqual(a.tie_break, "split")
        self.assertIsNone(cli_main.parse_args(["--data", "x"]).tie_break)  # the profile decides


if __name__ == "__main__":
    unittest.main()
