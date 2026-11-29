"""
End-to-End Integration Tests for SystematicTradingPipeline and main.py CLI Runner.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main as cli_main
from src.pipeline import CrossSectionalAlphaPipeline, PipelineConfig, SystematicTradingPipeline


class TestSystematicTradingPipeline(unittest.TestCase):
    """Integration tests covering synthetic multi-table CRSP, cached parquet fallback, and CLI."""

    @staticmethod
    def _build_synthetic_wrds_bundle(
        n_years: int = 2,
        n_permnos: int = 24,
        seed: int = 2025,
    ) -> dict[str, pd.DataFrame]:
        """Construct synthetic CRSP dsf, stocknames, and dsedelist tables."""
        rng = np.random.default_rng(seed)
        # Span 2021-01-04 through 2022-12-30 so Dec 2021 reconstitution yields active 2022 universe
        dates = pd.bdate_range("2021-01-04", f"{2020 + n_years}-12-30")
        permnos = [10000 + i for i in range(n_permnos)]

        idx = pd.MultiIndex.from_product([dates, permnos], names=["date", "permno"])
        n_rows = len(idx)
        base_signal = rng.normal(0.0, 1.0, size=n_rows)

        df_dsf = pd.DataFrame(
            {
                "prc": 40.0 + rng.uniform(-10.0, 60.0, size=n_rows),
                "vol": rng.uniform(500_000.0, 3_000_000.0, size=n_rows),
                "shrout": np.full(n_rows, 50_000.0, dtype="float64"),
                "signal_tmp": base_signal,
            },
            index=idx,
        )
        lagged = df_dsf["signal_tmp"].groupby(level="permno").shift(2).fillna(0.0)
        df_dsf["ret"] = 0.004 * lagged + rng.normal(0.0, 0.01, size=n_rows)
        df_dsf = df_dsf.drop(columns=["signal_tmp"]).reset_index()

        # Simulate one mid-2022 delisting for permno 10000
        delist_date = pd.Timestamp("2022-06-15")
        df_dsf = df_dsf[
            ~((df_dsf["permno"] == 10000) & (df_dsf["date"] > delist_date))
        ].reset_index(drop=True)

        df_stocknames = pd.DataFrame(
            {
                "permno": permnos,
                "namedt": pd.Timestamp("2020-01-01"),
                "nameenddt": pd.Timestamp("2025-12-31"),
                "shrcd": 11,
                "exchcd": 1,
                "siccd": 3571,
            }
        )

        df_dsedelist = pd.DataFrame(
            {
                "permno": [10000],
                "dlstdt": [delist_date],
                "dlstcd": [500],
                "dlret": [-0.25],
            }
        )

        return {
            "dsf": df_dsf,
            "stocknames": df_stocknames,
            "dsedelist": df_dsedelist,
        }

    def test_alias_identity(self) -> None:
        self.assertIs(CrossSectionalAlphaPipeline, SystematicTradingPipeline)

    def test_end_to_end_synthetic_pipeline_and_artifacts(self) -> None:
        bundle = self._build_synthetic_wrds_bundle(n_years=2, n_permnos=24, seed=42)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "reports"
            config = PipelineConfig(
                data_path=None,
                target_size=20,
                min_price=5.0,
                min_history_days=200,
                holding_period=5,
                execution_lag=1,
                n_splits=3,
                min_child_samples=10,
                num_quantiles=10,
                auto_adjust_quantiles=True,
                aum=25_000_000.0,
                liquidity_mode="ignore",
                output_dir=out_dir,
                save_artifacts=True,
                print_report=False,
            )

            pipeline = SystematicTradingPipeline(config=config)
            result = pipeline.run(raw_data=bundle)

            # Verify delisting adjustment and PIT universe filtering ran in Step 1
            market_panel = result["market_panel"]
            self.assertIn("ret_adj", market_panel.columns)
            self.assertIn("is_delisting_day", market_panel.columns)
            self.assertTrue(bool(market_panel.loc[(pd.Timestamp("2022-06-15"), 10000), "is_delisting_day"]))

            # Verify dynamic quantile adjustment for N=20 < 50
            eff = result["effective_params"]
            self.assertEqual(eff["effective_quantiles"], 3)
            self.assertEqual(eff["top_quantile"], 2)
            self.assertEqual(eff["bottom_quantile"], 0)

            # Verify dollar-neutrality and unit gross leverage on active weight dates
            weights = result["weights"]
            for _, grp in weights.groupby(level="date"):
                w = grp["weight"]
                if w.abs().sum() > 0:
                    self.assertAlmostEqual(float(w.sum()), 0.0, places=10)
                    self.assertAlmostEqual(float(w.abs().sum()), 1.0, places=10)

            # Verify non-null IC and attribution metrics
            ic_stats = result["ic_summary"]
            self.assertTrue(np.isfinite(ic_stats["mean_ic"]))
            self.assertGreater(ic_stats["n_valid_dates"], 10)

            attr = result["attribution"]
            for leg in ("gross", "net"):
                for key in (
                    "cumulative_return",
                    "annualized_return",
                    "annualized_volatility",
                    "sharpe_ratio",
                    "sortino_ratio",
                    "max_drawdown",
                    "calmar_ratio",
                ):
                    self.assertTrue(np.isfinite(attr[leg][key]), msg=f"{leg}.{key} not finite")

            self.assertTrue(np.isfinite(attr["cost_decomposition"]["annualized_turnover"]))
            self.assertGreater(attr["cost_decomposition"]["annualized_total_cost_drag_bps"], 0.0)

            # Verify artifact export
            artifacts = result["artifacts"]
            for artifact_key in ("predictions", "weights", "daily_performance", "metrics_summary"):
                self.assertIn(artifact_key, artifacts)
                self.assertTrue(artifacts[artifact_key].exists())

            with artifacts["metrics_summary"].open("r", encoding="utf-8") as f:
                metrics_json = json.load(f)
            self.assertIn("signal_ic", metrics_json)
            self.assertIn("gross", metrics_json)
            self.assertIn("net", metrics_json)
            self.assertIn("cost_decomposition", metrics_json)
            self.assertIn("SYSTEMATIC CROSS-SECTIONAL EQUITY ALPHA", result["tear_sheet"])

    def test_raw_crsp_parquet_fallback_pipeline(self) -> None:
        parquet_path = Path("raw_crsp_data.parquet")
        if not parquet_path.exists():
            self.skipTest("raw_crsp_data.parquet not present in repository root.")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "crsp_reports"
            config = PipelineConfig(
                data_path=parquet_path,
                holding_period=5,
                n_splits=5,
                aum=100_000_000.0,
                output_dir=out_dir,
                save_artifacts=True,
                print_report=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = SystematicTradingPipeline(config=config).run()

            self.assertEqual(result["effective_params"]["median_assets_per_date"], 5)
            self.assertEqual(result["effective_params"]["effective_quantiles"], 3)
            self.assertTrue(np.isfinite(result["ic_summary"]["mean_ic"]))
            self.assertTrue(np.isfinite(result["attribution"]["net"]["sharpe_ratio"]))
            self.assertTrue((out_dir / "predictions.parquet").exists())
            self.assertTrue((out_dir / "weights.parquet").exists())
            self.assertTrue((out_dir / "daily_performance.csv").exists())
            self.assertTrue((out_dir / "metrics_summary.json").exists())

    def test_cli_runner_local_and_mocked_wrds(self) -> None:
        parquet_path = Path("raw_crsp_data.parquet")
        if not parquet_path.exists():
            self.skipTest("raw_crsp_data.parquet not present in repository root.")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "cli_out"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                exit_code = cli_main.main(
                    [
                        "--data",
                        str(parquet_path),
                        "--output",
                        str(out_dir),
                        "--aum",
                        "100000000",
                        "--splits",
                        "5",
                        "--holding-period",
                        "5",
                        "--quiet",
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertTrue((out_dir / "metrics_summary.json").exists())

        # Verify --wrds delegates cleanly to WRDSFetcher.fetch_all without hitting network
        bundle = self._build_synthetic_wrds_bundle(n_years=2, n_permnos=12, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "wrds_cli_out"
            with patch("src.pipeline.WRDSFetcher.fetch_all", return_value=bundle) as mock_fetch:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    exit_code = cli_main.main(
                        [
                            "--wrds",
                            "--output",
                            str(out_dir),
                            "--splits",
                            "3",
                            "--liquidity-mode",
                            "ignore",
                            "--quiet",
                        ]
                    )
            self.assertEqual(exit_code, 0)
            mock_fetch.assert_called_once()
            self.assertTrue((out_dir / "daily_performance.csv").exists())

        # Missing file returns exit code 1
        with self.assertLogs("main", level="ERROR"):
            err_code = cli_main.main(["--data", "/nonexistent/path/missing.parquet", "--quiet"])
        self.assertEqual(err_code, 1)

    def test_execution_lag_alignment_and_delisting_exclusion(self) -> None:
        dates = pd.bdate_range("2023-01-02", periods=4)
        permnos = [101, 102, 103, 104]
        rows = []
        for d in dates:
            for p in permnos:
                # Simulate permno 104 delisting after d[0]
                if p == 104 and d > dates[0]:
                    continue
                ret = 0.0
                if d == dates[1]:
                    # Shock on d1: should NOT affect PnL for lag=1 signal from d0
                    ret = 0.10 if p == 103 else (-0.10 if p == 101 else 0.0)
                elif d == dates[2]:
                    # Return on d2: first return earned by d0 signal executed at d1 close
                    ret = 0.04 if p == 103 else (-0.02 if p == 101 else 0.0)
                rows.append(
                    {
                        "date": d,
                        "permno": p,
                        "ret_adj": ret,
                        "vol_21d": 0.0,
                        "adv_21d": 1e10,
                    }
                )
        market_panel = pd.DataFrame(rows).set_index(["date", "permno"]).sort_index()

        # Signal generated at d0 close: 101 lowest, 102 mid, 103/104 highest
        oof_preds = pd.DataFrame(
            {"pred": [1.0, 2.0, 3.0, 4.0]},
            index=pd.MultiIndex.from_product([[dates[0]], permnos], names=["date", "permno"]),
        )

        # 1. execution_lag=1: executes at d1 close across active assets {101, 102, 103}, earns d2 ret
        pipe_lag1 = SystematicTradingPipeline(
            PipelineConfig(
                execution_lag=1,
                fee_rate=0.0,
                impact_coeff=0.0,
                borrow_rate=0.0,
                liquidity_mode="ignore",
            )
        )
        w_lag1 = pipe_lag1.allocate_portfolio(
            oof_preds, num_quantiles=3, top_quantile=2, bottom_quantile=0, market_panel=market_panel
        )
        self.assertEqual(list(w_lag1.index.get_level_values("date").unique()), [dates[1]])
        self.assertNotIn((dates[1], 104), w_lag1.index)
        self.assertAlmostEqual(float(w_lag1["weight"].sum()), 0.0, places=12)
        self.assertAlmostEqual(float(w_lag1["weight"].abs().sum()), 1.0, places=12)

        sim_lag1 = pipe_lag1.simulate_backtest(w_lag1, market_panel)["daily_summary"]
        # Long 103 (+0.5 * 0.04) + Short 101 (-0.5 * -0.02) = +0.03
        self.assertAlmostEqual(float(sim_lag1.loc[dates[1], "gross_return"]), 0.03, places=12)

        # 2. execution_lag=0: executes immediately at d0 close across {101..104}
        # Quantiles for 4 assets into 3 bins: 101,102 -> q0 (-0.25 each); 103 -> q1 (0); 104 -> q2 (+0.5)
        # Earns d1 shock on 101: (-0.25) * (-0.10) = +0.025
        pipe_lag0 = SystematicTradingPipeline(
            PipelineConfig(
                execution_lag=0,
                fee_rate=0.0,
                impact_coeff=0.0,
                borrow_rate=0.0,
                liquidity_mode="ignore",
            )
        )
        w_lag0 = pipe_lag0.allocate_portfolio(
            oof_preds, num_quantiles=3, top_quantile=2, bottom_quantile=0, market_panel=market_panel
        )
        sim_lag0 = pipe_lag0.simulate_backtest(w_lag0, market_panel)["daily_summary"]
        self.assertAlmostEqual(float(sim_lag0.loc[dates[0], "gross_return"]), 0.025, places=12)


if __name__ == "__main__":
    unittest.main()
