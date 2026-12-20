"""Tests for the version-2 methodology switches. Every switch is off in the v1 profile."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd

import main as cli_main
from src.evaluation.attribution import factor_regression, hac_ols
from src.features.engine import CrossSectionalFeatureEngine
from src.models.walk_forward import WalkForwardModelEngine
from src.pipeline import PROFILES, PipelineConfig, SystematicTradingPipeline
from src.validation.splitters import ResearchScheduleSplitter
from tests import test_pipeline as _tp  # module import: avoids collecting its TestCase twice

_build_synthetic_wrds_bundle = _tp.TestSystematicTradingPipeline._build_synthetic_wrds_bundle

SMALL = dict(
    data_path=None, target_size=20, min_history_days=240,
    lgb_depth_leaves_grid={2: (4,)}, lgb_min_child_samples_grid=(250,), lgb_learning_rate_grid=(0.05,),
    lgb_n_estimators=60, lgb_early_stopping_rounds=10, ridge_alphas=(100.0,), n_jobs=1,
    bootstrap_n_boot=20, save_artifacts=False, print_report=False, run_final_test=True,
)
# The synthetic data end in 2024, so v2 is tested with 2024 standing in for the held-out year.
V2_ON_SYNTHETIC = dict(end_date="2024-12-31", test_start="2024-01-02", test_end="2024-12-31")


def _factors(dates: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    return pd.DataFrame({"date": dates, **{c: g.normal(0, 0.01, len(dates)) for c in ("mktrf", "smb", "hml", "umd")}})


class TestProfiles(unittest.TestCase):
    def test_v1_profile_is_exactly_the_published_configuration(self) -> None:
        self.assertEqual(asdict(PipelineConfig.for_profile("v1")), asdict(PipelineConfig()))

    def test_v2_profile_turns_every_fix_on(self) -> None:
        c = PipelineConfig.for_profile("v2")
        self.assertEqual((c.tie_break, c.h5_benchmark, c.profile), ("split", "equal", "v2"))
        self.assertTrue(c.trim_period_end and c.skip_entry_on_delisting_day and c.primary_paired_test and c.factor_attribution)
        self.assertEqual(c.early_stopping_holdout_days, 252)
        self.assertEqual((c.test_start, c.end_date), ("2025-01-02", "2025-12-31"))
        self.assertEqual((c.val_start, c.val_end), ("2022-01-01", "2023-12-31"))
        self.assertEqual(set(PROFILES), {"v1", "v2"})
        with self.assertRaises(ValueError):
            PipelineConfig.for_profile("v3")

    def test_cli_profile_defaults_do_not_override_the_profile(self) -> None:
        a = cli_main.parse_args(["--profile", "v2"])
        for k in ("start_date", "end_date", "tie_break", "wrds_cache_dir"):
            self.assertIsNone(getattr(a, k))


class TestSplitterTrim(unittest.TestCase):
    def test_no_evaluation_label_runs_past_its_window(self) -> None:
        cal = pd.bdate_range("2019-01-01", "2024-03-29")
        df = pd.DataFrame({"x": 0.0}, pd.MultiIndex.from_product([cal, [1, 2]], names=["date", "permno"]))
        pos = {d: i for i, d in enumerate(cal)}
        plain = ResearchScheduleSplitter(calendar_dates=cal, dev_start="2019-01-01", dev_val_years=(2021,))
        trim = ResearchScheduleSplitter(calendar_dates=cal, dev_start="2019-01-01", dev_val_years=(2021,), label_span=6)
        _, v0 = plain.get_quarantined_val_split(df)
        _, v1 = trim.get_quarantined_val_split(df)
        d0 = pd.DatetimeIndex(df.index.get_level_values("date")[v0]).unique()
        d1 = pd.DatetimeIndex(df.index.get_level_values("date")[v1]).unique()
        end = pos[cal[cal <= pd.Timestamp("2023-12-31")][-1]]
        self.assertEqual(len(d0) - len(d1), 6)
        self.assertEqual(pos[d1.max()] + 6, end)
        self.assertEqual(d0.min(), d1.min())
        # dev folds are trimmed the same way (the 2021 fold no longer scores January 2022 returns)
        (_, _, f0), (_, _, f1) = list(plain.iter_dev_splits(df))[0], list(trim.iter_dev_splits(df))[0]
        self.assertEqual(len(f0) - len(f1), 12)


class TestEarlyStoppingSlice(unittest.TestCase):
    def test_early_stopping_never_sees_the_scored_fold(self) -> None:
        dates = pd.bdate_range("2015-01-01", "2019-12-31")
        g = np.random.default_rng(0)
        ix = pd.MultiIndex.from_product([dates, range(30)], names=["date", "permno"])
        panel = pd.DataFrame({"f1_z": g.normal(size=len(ix)), "f2_z": g.normal(size=len(ix)), "fwd_ret_5d": g.normal(size=len(ix))}, ix)
        seen: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
        orig = lgb.LGBMRegressor.fit

        def spy(self, X, y, *a, eval_X=None, **k):
            seen.append((X.index.get_level_values("date").max(), eval_X.index.get_level_values("date").min(), eval_X.index.get_level_values("date").max()))
            return orig(self, X, y, *a, eval_X=eval_X, **k)

        split = ResearchScheduleSplitter(dev_start="2015-01-01", dev_end="2019-12-31", dev_val_years=(2018, 2019), calendar_dates=dates)
        eng = WalkForwardModelEngine(estimator=lgb.LGBMRegressor(n_estimators=20, verbosity=-1), cv_splitter=split,
                                     feature_cols=["f1_z", "f2_z"], early_stopping_rounds=5, early_stopping_holdout_days=252)
        with patch.object(lgb.LGBMRegressor, "fit", spy):
            out = eng.fit_predict(panel)
        self.assertEqual(len(seen), 2)
        pos = {d: i for i, d in enumerate(dates)}
        for (fit_end, stop_start, stop_end), yr in zip(seen, (2018, 2019)):
            self.assertLess(stop_end, pd.Timestamp(f"{yr}-01-01"))          # stop slice is inside training
            self.assertEqual(pos[stop_start] - pos[fit_end], 7)            # with a 6-day purge before it
        self.assertEqual(set(out.index.get_level_values("date").year), {2018, 2019})


class TestAttribution(unittest.TestCase):
    def test_hac_ols_matches_statsmodels(self) -> None:
        try:
            import statsmodels.api as sm
        except ImportError:
            self.skipTest("statsmodels not installed")
        g = np.random.default_rng(1)
        X = np.column_stack([np.ones(400), g.normal(size=(400, 3))])
        e = np.convolve(g.normal(size=404), np.ones(5) / 5, mode="valid")
        y = X @ np.array([0.001, 0.5, -0.2, 0.1]) + e * 0.01
        b, se, r2 = hac_ols(y, X, max_lags=5)
        ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
        np.testing.assert_allclose(b, ref.params, rtol=1e-10)
        np.testing.assert_allclose(se, ref.bse, rtol=1e-8)
        self.assertAlmostEqual(r2, ref.rsquared, places=10)

    def test_factor_regression_recovers_known_loadings(self) -> None:
        d = pd.bdate_range("2020-01-01", periods=3000)
        f = _factors(d)
        y = pd.Series(0.0004 + 1.2 * f["mktrf"].to_numpy() - 0.5 * f["umd"].to_numpy(), index=d)
        out = factor_regression(y, f)
        self.assertAlmostEqual(out["alpha_daily"], 0.0004, places=12)
        self.assertAlmostEqual(out["beta_mktrf"], 1.2, places=10)
        self.assertAlmostEqual(out["beta_umd"], -0.5, places=10)


class TestV2Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = _build_synthetic_wrds_bundle(n_permnos=20, seed=4)
        cls.raw["factors"] = _factors(pd.DatetimeIndex(cls.raw["dsi"]["date"]))
        cfg = PipelineConfig.for_profile("v2", **SMALL, **V2_ON_SYNTHETIC)
        cls.res = SystematicTradingPipeline(cfg).run(raw_data=cls.raw)
        cls.hist = SystematicTradingPipeline(cfg).ingest_and_adjust(raw_data=cls.raw)["history_panel"]

    def test_primary_paired_test_is_the_difference_of_h4_and_h1(self) -> None:
        for reg in ("validation", "final_test"):
            r = self.res[reg]
            pt = r["primary_test"]
            diff = (r["hypothesis_series"]["H_4"] - r["hypothesis_series"]["H_1"]).dropna()
            pd.testing.assert_series_equal(pt["daily_difference"], diff.rename("H_6"))
            self.assertTrue(0.0 <= pt["p_value_two_sided"] <= 1.0)
            tab = r["bootstrap"]["summary_table"]
            self.assertIn("H_6", set(tab.index) | set(tab.get("strategy", [])))
            self.assertEqual(len(r["fdr_table"]), 5)  # H_6 is primary, not added to the H_1..H_5 family

    def test_factor_attribution_is_reported(self) -> None:
        fa = self.res["validation"]["factor_attribution"]
        for k in ("H_1", "H_4", "H_6", "lgbm_long_only_excess"):
            self.assertIn("alpha_annualized", fa[k])

    def test_equal_weighted_h5_benchmark(self) -> None:
        r = self.res["validation"]
        bench = r["cap_weighted_benchmark"]["returns"]
        ret = self.hist["ret_adj"]
        members = self.res["target_panel"].index
        for d in bench.index[3:8]:
            m = members[members.get_level_values("date") == d]
            self.assertAlmostEqual(float(ret.reindex(m).dropna().mean()), float(bench.loc[d]), places=14)
        self.assertEqual(r["benchmark_kind"], "equal")

    def test_validation_positions_end_inside_their_period(self) -> None:
        net = self.res["validation"]["strategies"]["H_4"]["realized_net_returns"]
        self.assertLessEqual(net.dropna().index.max(), pd.Timestamp("2023-12-31"))

    def test_no_entry_on_a_delisting_day(self) -> None:
        dl = set(self.hist.index[self.hist["is_delisting_day"].fillna(False).astype(bool)])
        self.assertTrue(dl, "test data must contain a delisting")
        for reg in ("validation", "final_test"):
            for key, s in self.res[reg]["strategies"].items():
                w = s["weights"]
                held = set(w.index[w["weight"] != 0]) if isinstance(w.index, pd.MultiIndex) else set()
                self.assertFalse(held & dl, f"{reg} {key} enters a stock on its delisting day")

    def test_v2_without_factor_file_still_runs(self) -> None:
        raw = {k: v for k, v in self.raw.items() if k != "factors"}
        cfg = PipelineConfig.for_profile("v2", **{**SMALL, "run_final_test": False}, **V2_ON_SYNTHETIC)
        res = SystematicTradingPipeline(cfg).run(raw_data=raw)
        self.assertEqual(res["validation"]["factor_attribution"]["status"], "skipped: no factor returns loaded")


class TestEngineering(unittest.TestCase):
    def test_existing_results_are_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "metrics_summary.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                SystematicTradingPipeline(PipelineConfig(**{**SMALL, "save_artifacts": True, "output_dir": tmp})).run(raw_data={})

    def test_tuning_checkpoint_is_written(self) -> None:
        raw = _build_synthetic_wrds_bundle(n_permnos=15, seed=8)
        with tempfile.TemporaryDirectory() as tmp:
            SystematicTradingPipeline(PipelineConfig(**{**SMALL, "target_size": 15, "run_final_test": False, "save_artifacts": True, "output_dir": tmp})).run(raw_data=raw)
            self.assertTrue((Path(tmp) / "checkpoint" / "tuning.json").exists())
            self.assertTrue((Path(tmp) / "checkpoint" / "lgbm_tuning_results.csv").exists())

    def test_duplicate_stock_rows_are_reported(self) -> None:
        raw = _build_synthetic_wrds_bundle(n_permnos=10, seed=2)
        raw["dsf"] = pd.concat([raw["dsf"], raw["dsf"].iloc[:3]])
        with self.assertLogs("src.pipeline", level="WARNING") as log:
            chk = SystematicTradingPipeline(PipelineConfig(**{**SMALL, "target_size": 10})).ingest_and_adjust(raw_data=raw)["input_checks"]
        self.assertEqual(chk["duplicates_dropped"], 3)
        self.assertIn("3 duplicated", "".join(log.output))

    def test_thin_days_are_reported(self) -> None:
        raw = _build_synthetic_wrds_bundle(n_permnos=10, seed=2)
        d = raw["dsf"]
        day = d["date"].unique()[100]
        raw["dsf"] = d[~((d["date"] == day) & (d["permno"] != d["permno"].min()))]
        chk = SystematicTradingPipeline(PipelineConfig(**{**SMALL, "target_size": 10})).ingest_and_adjust(raw_data=raw)["input_checks"]
        self.assertIn(str(pd.Timestamp(day).date()), chk["thin_dates"])

    def test_ic_alarm(self) -> None:
        p = SystematicTradingPipeline(PipelineConfig(**SMALL))
        alarms: list[str] = []
        p._ic_alarm("x", 0.02, alarms)
        p._ic_alarm("y", 0.47, alarms)
        self.assertEqual(len(alarms), 1)
        self.assertIn("0.470", alarms[0])

    def test_vectorised_clipping_matches_the_original_rule(self) -> None:
        e = CrossSectionalFeatureEngine()
        g = np.random.default_rng(0)
        D = pd.bdate_range("2020-01-01", periods=120)
        x = g.standard_t(2, (120, 40))
        x[::7, :30] = 1.0        # MAD = 0: quantile fallback
        x[3::11] = np.nan        # empty days
        x[g.random(x.shape) < 0.05] = np.nan
        df = pd.DataFrame({"a": x.ravel()}, pd.MultiIndex.from_product([D, range(40)], names=["date", "permno"]))
        old = df["a"].groupby(level="date", sort=False).transform(e._winsorize_mad_series, lq=0.01, uq=0.99).to_numpy()
        new = e.winsorize_cross_section(df, ["a"])["a"].to_numpy()
        self.assertTrue(np.array_equal(old, new, equal_nan=True))

    def test_tests_do_not_need_the_wrds_package(self) -> None:
        code = "import sys; import src.pipeline, src.data.wrds_fetcher; print('wrds' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
        self.assertEqual(out.stdout.strip(), "False", out.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
