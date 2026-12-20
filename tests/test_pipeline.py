"""
End-to-End Integration Tests for Phase 3.5 SystematicTradingPipeline and main.py CLI.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main as cli_main
from src.pipeline import (
    CrossSectionalAlphaPipeline,
    PipelineConfig,
    SystematicTradingPipeline,
)


class TestSystematicTradingPipeline(unittest.TestCase):
    """Integration tests covering Phase 3.5 multi-table bundle, 2024 lock, and CLI."""

    @staticmethod
    def _build_synthetic_wrds_bundle(
        n_permnos: int = 16,
        seed: int = 2025,
    ) -> dict[str, pd.DataFrame]:
        """Construct synthetic 2014-2024 WRDS bundle (dsf, stocknames, dsedelist, dsi, ff_factors)."""
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2014-01-02", "2024-12-31")
        dates = dates[dates != pd.Timestamp("2024-12-25")]
        permnos = [10000 + i for i in range(n_permnos)]

        mkt_rets = rng.normal(0.0003, 0.01, size=len(dates))
        df_dsi = pd.DataFrame({"date": dates, "vwretd": mkt_rets})
        df_ff = pd.DataFrame({"date": dates, "rf": np.full(len(dates), 0.0001)})

        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        n_rows = len(idx)
        base_sig = rng.normal(0.0, 1.0, size=n_rows)

        df_dsf = pd.DataFrame(
            {
                "prc": 40.0 + rng.uniform(-10.0, 60.0, size=n_rows),
                "vol": rng.uniform(500_000.0, 3_000_000.0, size=n_rows),
                "shrout": np.full(n_rows, 50_000.0, dtype="float64"),
                "sig_tmp": base_sig,
            },
            index=idx,
        )
        lagged = df_dsf["sig_tmp"].groupby(level="permno").shift(3).fillna(0.0)
        mkt_map = pd.Series(mkt_rets, index=dates)
        date_mkt = df_dsf.index.get_level_values("date").map(mkt_map).to_numpy()
        df_dsf["ret"] = date_mkt + 0.004 * lagged + rng.normal(0.0, 0.008, size=n_rows)
        df_dsf = df_dsf.drop(columns=["sig_tmp"]).reset_index()

        # Simulate one mid-2022 Shumway distress delisting (permno 10000) and one merger missing dlret (permno 10001)
        delist_distress_dt = pd.Timestamp("2022-06-15")
        delist_merger_dt = pd.Timestamp("2023-04-14")
        df_dsf = df_dsf[
            ~(
                ((df_dsf["permno"] == 10000) & (df_dsf["date"] > delist_distress_dt))
                | ((df_dsf["permno"] == 10001) & (df_dsf["date"] > delist_merger_dt))
            )
        ].reset_index(drop=True)

        df_stocknames = pd.DataFrame(
            {
                "permno": permnos,
                "namedt": pd.Timestamp("2013-01-01"),
                "nameenddt": pd.Timestamp("2025-12-31"),
                "shrcd": 11,
                "exchcd": 1,
                "siccd": 3571,
            }
        )

        df_dsedelist = pd.DataFrame(
            {
                "permno": [10000, 10001],
                "dlstdt": [delist_distress_dt, delist_merger_dt],
                "dlstcd": [500, 200],
                "dlret": [-0.25, np.nan],  # 200 with NaN -> UNRESOLVED audit log
            }
        )

        return {
            "dsf": df_dsf,
            "stocknames": df_stocknames,
            "dsedelist": df_dsedelist,
            "dsi": df_dsi,
            "ff_factors": df_ff,
        }

    def test_alias_and_config_defaults(self) -> None:
        self.assertIs(CrossSectionalAlphaPipeline, SystematicTradingPipeline)
        cfg = PipelineConfig()
        self.assertEqual(cfg.num_quantiles, 5)
        self.assertEqual(cfg.n_cohorts, 5)
        self.assertEqual(cfg.purge_days, 6)
        self.assertFalse(cfg.run_final_test)
        self.assertFalse(cfg.use_market_impact)
        self.assertFalse(cfg.run_alphalens)
        self.assertTrue(cfg.require_pit_universe)

    def test_missing_pit_universe_or_ff_raises_explicit_error(self) -> None:
        bundle = self._build_synthetic_wrds_bundle(n_permnos=12, seed=1)

        # Missing stocknames -> must raise ValueError (no silent fallback)
        no_names = {k: v for k, v in bundle.items() if k != "stocknames"}
        pipe = SystematicTradingPipeline(
            PipelineConfig(data_path=None, print_report=False, save_artifacts=False)
        )
        with self.assertRaises(ValueError):
            pipe.run(raw_data=no_names)

        # Missing shrout -> must raise ValueError
        no_shrout = dict(bundle)
        no_shrout["dsf"] = bundle["dsf"].drop(columns=["shrout"])
        with self.assertRaises(ValueError):
            pipe.run(raw_data=no_shrout)

        # Missing ff_factors without explicit fallback -> must raise ValueError
        no_ff = {k: v for k, v in bundle.items() if k != "ff_factors"}
        with self.assertRaises(ValueError):
            pipe.run(raw_data=no_ff)

    def test_end_to_end_phase35_default_locked_and_unlocked_2024(self) -> None:
        bundle = self._build_synthetic_wrds_bundle(n_permnos=15, seed=42)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "reports"
            base_kwargs = dict(
                data_path=None,
                target_size=15,
                min_price=5.0,
                min_history_days=240,
                lgb_depth_leaves_grid={2: (3, 4), 3: (6,)},
                lgb_min_child_samples_grid=(50,),
                lgb_learning_rate_grid=(0.05,),
                lgb_n_estimators=50,
                lgb_early_stopping_rounds=15,
                n_jobs=1,
                bootstrap_n_boot=200,
                output_dir=out_dir,
                save_artifacts=True,
                print_report=False,
            )

            # 1. Default run_final_test=False: 2024 locked!
            res_locked = SystematicTradingPipeline(
                PipelineConfig(**base_kwargs, run_final_test=False)
            ).run(raw_data=bundle)

            self.assertFalse(res_locked["final_test_executed"])
            self.assertNotIn("final_test", res_locked)
            self.assertEqual(len(res_locked["delisting_unresolved_log"]), 1)
            self.assertEqual(int(res_locked["delisting_unresolved_log"].iloc[0]["permno"]), 10001)

            val = res_locked["validation"]
            self.assertIsNone(val["alphalens"])
            self.assertEqual(set(val["hypothesis_series"].keys()), {"H_1", "H_2", "H_3", "H_4", "H_5"})
            self.assertEqual(list(val["fdr_table"].index), ["H_1", "H_2", "H_3", "H_4", "H_5"])
            self.assertEqual(set(val["bootstrap"]["results"].keys()), {"H_1", "H_2", "H_3", "H_4", "H_5"})

            # Verify impact_cost == 0.0 when use_market_impact=False
            for strat in val["strategies"].values():
                self.assertTrue((strat["simulation"]["daily_summary"]["impact_cost"] == 0.0).all())

            # Verify rf subtracted once in standalone excess returns, and NOT subtracted again in H_5
            lgb_lo_net = val["strategies"]["lgbm_long_only"]["realized_net_returns"]
            lgb_lo_excess = val["strategies"]["lgbm_long_only"]["attribution"]["net_excess_returns"]
            cw_ret = val["cap_weighted_benchmark"]["returns"]
            cw_excess = val["cap_weighted_benchmark"]["attribution"]["net_excess_returns"]
            common_dt = lgb_lo_net.index.intersection(cw_ret.index)
            np.testing.assert_allclose(
                (lgb_lo_net.loc[common_dt] - lgb_lo_excess.loc[common_dt]).to_numpy(),
                0.0001,
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                val["hypothesis_series"]["H_5"].loc[common_dt].to_numpy(),
                (lgb_lo_net.loc[common_dt] - cw_ret.loc[common_dt]).to_numpy(),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                val["hypothesis_series"]["H_5"].loc[common_dt].to_numpy(),
                (lgb_lo_excess.loc[common_dt] - cw_excess.loc[common_dt]).to_numpy(),
                rtol=1e-12,
            )

            with res_locked["artifacts"]["metrics_summary"].open("r", encoding="utf-8") as f:
                summary_json = json.load(f)
            self.assertEqual(summary_json["final_test"]["status"], "LOCKED (run_final_test=False)")

            # 2. Explicit run_final_test=True: unlocks 2024 test through 2024-12-20
            out_dir_2 = Path(tmpdir) / "reports_unlocked"
            base_kwargs["output_dir"] = out_dir_2
            res_unlocked = SystematicTradingPipeline(
                PipelineConfig(**base_kwargs, run_final_test=True)
            ).run(raw_data=bundle)

            self.assertTrue(res_unlocked["final_test_executed"])
            self.assertIn("final_test", res_unlocked)
            test_pred_dates = res_unlocked["model_predictions"]["final_test"]["lgbm"].index.get_level_values("date")
            self.assertEqual(test_pred_dates.max(), pd.Timestamp("2024-12-20"))
            self.assertEqual(list(res_unlocked["final_test"]["fdr_table"].index), ["H_1", "H_2", "H_3", "H_4", "H_5"])

    def test_cli_runner_wrds_mock_and_error_handling(self) -> None:
        bundle = self._build_synthetic_wrds_bundle(n_permnos=10, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "wrds_cache"
            data_dir.mkdir(parents=True, exist_ok=True)
            bundle["dsf"].to_parquet(data_dir / "crsp_dsf.parquet", index=False)
            bundle["stocknames"].to_parquet(data_dir / "crsp_stocknames.parquet", index=False)
            bundle["dsedelist"].to_parquet(data_dir / "crsp_dsedelist.parquet", index=False)
            bundle["dsi"].to_parquet(data_dir / "crsp_dsi.parquet", index=False)
            bundle["ff_factors"].to_parquet(data_dir / "ff_factors_daily.parquet", index=False)

            # Verify parser defaults match Phase 3.5
            args = cli_main.parse_args(["--data", str(data_dir)])
            self.assertEqual(args.quantiles, 5)
            self.assertAlmostEqual(args.fee_bps, 5.0)
            self.assertAlmostEqual(args.borrow_bps, 50.0)
            self.assertFalse(args.use_market_impact)
            self.assertFalse(args.run_final_test)
            self.assertFalse(args.run_alphalens)

            # Test --wrds delegation with fast LightGBM grid for unit test speed
            out_dir = Path(tmpdir) / "cli_out"
            with patch("src.pipeline.WRDSFetcher.fetch_all", return_value=bundle) as mock_fetch:
                with (
                    patch("src.models.walk_forward.ConstrainedLightGBMTuner.DEFAULT_DEPTH_LEAVES", {2: (3,)}),
                    patch("src.models.walk_forward.ConstrainedLightGBMTuner.DEFAULT_MIN_CHILD_SAMPLES", (50,)),
                    patch("src.models.walk_forward.ConstrainedLightGBMTuner.DEFAULT_LEARNING_RATES", (0.05,)),
                    patch.object(PipelineConfig, "lgb_min_child_samples_grid", (50,)),
                    patch.object(PipelineConfig, "lgb_learning_rate_grid", (0.05,)),
                    patch.object(PipelineConfig, "lgb_depth_leaves_grid", {2: (3,)}),
                    patch.object(PipelineConfig, "lgb_n_estimators", 40),
                    patch.object(PipelineConfig, "min_history_days", 240),
                    patch.object(PipelineConfig, "target_size", 10),
                    patch.object(PipelineConfig, "n_jobs", 1),
                ):
                    exit_code = cli_main.main(
                        [
                            "--wrds",
                            "--output",
                            str(out_dir),
                            "--bootstrap-reps",
                            "100",
                            "--quiet",
                        ]
                    )
            self.assertEqual(exit_code, 0)
            mock_fetch.assert_called_once()
            self.assertTrue((out_dir / "metrics_summary.json").exists())

        with tempfile.TemporaryDirectory() as tmp_out:
            with self.assertLogs("main", level="ERROR") as log:
                err_code = cli_main.main(
                    ["--data", "/nonexistent/path/missing_dir", "--output", tmp_out, "--quiet"]
                )
        self.assertEqual(err_code, 1)
        self.assertNotIn("FileExistsError", "".join(log.output))  # fails on the data, not the output folder

    def test_warmup_history_zero_missingness_and_reconstitution_exit_returns(self) -> None:
        # Construct 2014-2016 data with 6 stocks:
        # - 10001..10004: in PIT universe for both 2015 and 2016
        # - 10005: high mkt cap in Dec 2014 (in 2015 universe), drops mkt cap in Dec 2015
        #   so it EXITS Top-5 on Jan 4, 2016, while continuing to trade with +0.05/day in Jan 2016!
        # - 10006: low mkt cap in Dec 2014 (excluded in 2015), high mkt cap in Dec 2015
        #   so it ENTERS Top-5 on Jan 4, 2016 with 252+ days of 2015 history!
        dates = pd.bdate_range("2014-01-02", "2016-02-15")
        rng = np.random.default_rng(123)
        mkt_rets = rng.normal(0.0005, 0.01, size=len(dates))
        df_dsi = pd.DataFrame({"date": dates, "vwretd": mkt_rets})
        df_ff = pd.DataFrame({"date": dates, "rf": np.zeros(len(dates))})

        rows = []
        for idx_d, d in enumerate(dates):
            for p in [10001, 10002, 10003, 10004, 10005, 10006]:
                if p == 10005:
                    prc = 100.0 if d.year <= 2014 or (d.year == 2015 and d.month < 12) else 10.0
                    ret = 0.05 if (d.year == 2016 and d.month == 1) else float(0.8 * mkt_rets[idx_d] + 0.001)
                elif p == 10006:
                    prc = 10.0 if d.year <= 2014 or (d.year == 2015 and d.month < 12) else 120.0
                    ret = float(1.1 * mkt_rets[idx_d] - 0.001)
                else:
                    prc = 50.0 + p % 10
                    ret = float((0.7 + 0.1 * (p % 4)) * mkt_rets[idx_d] + 0.0005 * (p % 3))
                rows.append({
                    "date": d,
                    "permno": p,
                    "prc": prc,
                    "ret": ret,
                    "vol": 1_000_000.0,
                    "shrout": 10_000.0,
                })

        df_dsf = pd.DataFrame(rows)
        df_stocknames = pd.DataFrame({
            "permno": [10001, 10002, 10003, 10004, 10005, 10006],
            "namedt": pd.Timestamp("2013-01-01"),
            "nameenddt": pd.Timestamp("2020-12-31"),
            "shrcd": 11,
            "exchcd": 1,
            "siccd": 3571,
        })
        bundle = {"dsf": df_dsf, "stocknames": df_stocknames, "dsi": df_dsi, "ff_factors": df_ff}

        pipe = SystematicTradingPipeline(
            PipelineConfig(data_path=None, target_size=5, min_history_days=240, print_report=False)
        )
        ingested = pipe.ingest_and_adjust(raw_data=bundle)
        feat_panel = pipe.engineer_features(
            ingested["market_panel"], df_dsi=ingested["dsi"], history_panel=ingested["history_panel"]
        )
        target_panel = pipe.build_targets(
            feat_panel, df_dsi=ingested["dsi"], history_panel=ingested["history_panel"]
        )

        # 1. On 2015-01-02 (first universe date): all 5 constituents have 0% missingness for mom_12_1 & beta_252d
        jan_2015 = pd.Timestamp("2015-01-02")
        cs_2015 = feat_panel.loc[jan_2015]
        self.assertEqual(len(cs_2015), 5)
        self.assertTrue((cs_2015["mom_12_1_missing"] == 0.0).all())
        self.assertTrue((cs_2015["beta_252d_missing"] == 0.0).all())
        # Cross-sectional z-scoring strictly over active 5 PIT constituents => mean == 0, std == 1
        self.assertAlmostEqual(float(cs_2015["mom_12_1_z"].mean()), 0.0, places=10)
        self.assertAlmostEqual(float(cs_2015["mom_12_1_z"].std(ddof=1)), 1.0, places=10)

        # 2. On 2016-01-04 (first 2016 date): 10006 enters PIT universe with 0% missingness
        jan_2016 = pd.Timestamp("2016-01-04")
        self.assertIn((jan_2016, 10006), feat_panel.index)
        self.assertNotIn((jan_2016, 10005), feat_panel.index)
        self.assertEqual(float(feat_panel.loc[(jan_2016, 10006), "mom_12_1_missing"]), 0.0)
        self.assertEqual(float(feat_panel.loc[(jan_2016, 10006), "beta_252d_missing"]), 0.0)

        # 3. Reconstitution exit target: 10005 on 2015-12-30 enters at 2015-12-31 close and earns
        #    Jan 2016 returns (+0.05/day across t+2..t+6 => 1.05^5 - 1), NOT 0% cash!
        dec_30 = pd.Timestamp("2015-12-30")
        expected_10005_fwd = (1.05 ** 5) - 1.0
        self.assertAlmostEqual(float(target_panel.loc[(dec_30, 10005), "fwd_ret_5d"]), expected_10005_fwd, places=8)

        # 4. BacktestSimulator using history_panel across Dec 31 -> Jan 2 earns +0.05/day on 10005
        w_df = pd.DataFrame(
            [[1.0, 0.0]],
            index=[pd.Timestamp("2015-12-31")],
            columns=[10005, 10001],
        )
        from src.portfolio import BacktestSimulator, TransactionCostModel
        sim = BacktestSimulator(
            cost_model=TransactionCostModel(fee_rate=0.0, borrow_rate=0.0),
            n_cohorts=5,
        )
        sim_out = sim.run(weights=w_df, returns=ingested["history_panel"], return_col="ret_adj")
        # First interval 2015-12-31 -> 2016-01-04 (booked on 2015-12-31): 0.20 * 0.05 = 0.01
        self.assertAlmostEqual(float(sim_out["daily_summary"].loc[pd.Timestamp("2015-12-31"), "gross_return"]), 0.01, places=10)
        # Continues holding across Jan 2016 without being misclassified as delisted
        self.assertGreater(float(sim_out["executed_weights"].loc[pd.Timestamp("2016-01-04"), 10005]), 0.0)


if __name__ == "__main__":
    unittest.main()
