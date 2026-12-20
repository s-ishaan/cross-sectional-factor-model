"""
Walk-Forward Machine Learning Execution, Constrained Hyperparameter Tuning,
Leaf Concentration Diagnostics, and Information Coefficient Engine.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import Ridge

from src.validation.splitters import PurgedWalkForwardCV, ResearchScheduleSplitter


def compute_leaf_concentration_diagnostic(
    model: lgb.LGBMRegressor,
    X: pd.DataFrame,
    permnos: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Compute per-leaf unique permno counts and max single-stock share diagnostics.

    Uses model.predict(X, pred_leaf=True) to inspect whether constrained trees are
    memorizing individual securities or splitting across broad cross-sections.
    """
    if X.empty:
        return {
            "n_samples": 0,
            "n_trees": 0,
            "n_occupied_leaves": 0,
            "min_leaf_samples": 0,
            "median_leaf_samples": 0.0,
            "max_leaf_share": float("nan"),
            "min_unique_permnos_per_leaf": 0,
            "median_unique_permnos_per_leaf": 0.0,
            "mean_unique_permnos_per_leaf": 0.0,
            "max_single_stock_share": float("nan"),
            "mean_single_stock_share": float("nan"),
            "median_single_stock_share": float("nan"),
        }

    if permnos is None:
        if isinstance(X.index, pd.MultiIndex) and "permno" in X.index.names:
            permno_arr = X.index.get_level_values("permno").to_numpy()
        else:
            permno_arr = np.arange(len(X))
    else:
        permno_arr = np.asarray(list(permnos))

    leaf_matrix = np.asarray(model.predict(X, pred_leaf=True), dtype="int64")
    if leaf_matrix.ndim == 1:
        leaf_matrix = leaf_matrix[:, None]

    n_samples, n_trees = leaf_matrix.shape
    leaf_sample_counts: list[int] = []
    unique_permno_counts: list[int] = []
    single_stock_shares: list[float] = []

    for tree_idx in range(n_trees):
        tree_leaves = leaf_matrix[:, tree_idx]
        unique_leaves, inverse, counts = np.unique(
            tree_leaves, return_inverse=True, return_counts=True
        )
        for leaf_pos in range(len(unique_leaves)):
            n_leaf = int(counts[leaf_pos])
            leaf_permnos = permno_arr[inverse == leaf_pos]
            _, perm_counts = np.unique(leaf_permnos, return_counts=True)
            leaf_sample_counts.append(n_leaf)
            unique_permno_counts.append(int(len(perm_counts)))
            single_stock_shares.append(float(perm_counts.max()) / float(n_leaf))

    return {
        "n_samples": int(n_samples),
        "n_trees": int(n_trees),
        "n_occupied_leaves": int(len(leaf_sample_counts)),
        "min_leaf_samples": int(min(leaf_sample_counts)),
        "median_leaf_samples": float(np.median(leaf_sample_counts)),
        "max_leaf_share": float(max(leaf_sample_counts)) / float(n_samples),
        "min_unique_permnos_per_leaf": int(min(unique_permno_counts)),
        "median_unique_permnos_per_leaf": float(np.median(unique_permno_counts)),
        "mean_unique_permnos_per_leaf": float(np.mean(unique_permno_counts)),
        "max_single_stock_share": float(max(single_stock_shares)),
        "mean_single_stock_share": float(np.mean(single_stock_shares)),
        "median_single_stock_share": float(np.median(single_stock_shares)),
    }


class WalkForwardModelEngine:
    """Executes purged walk-forward training, OOF prediction, and Spearman IC evaluation."""

    DEFAULT_TARGET_COL: str = "fwd_ret_5d"

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        cv_splitter: Optional[Any] = None,
        feature_cols: Optional[Sequence[str]] = None,
        target_col: str = DEFAULT_TARGET_COL,
        dropna_features: Optional[bool] = None,
        early_stopping_rounds: Optional[int] = 50,
        early_stopping_holdout_days: Optional[int] = None,
        holdout_purge_days: int = 6,
    ) -> None:
        """Initialize the walk-forward ML engine.

        Args:
            estimator: Scikit-learn compatible regressor. Defaults to constrained
                LGBMRegressor (max_depth=3, num_leaves=8, min_child_samples=250,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8).
            cv_splitter: Purged CV splitter (default: PurgedWalkForwardCV(purge_days=6)).
            feature_cols: Explicit sequence of feature column names. If None, auto-detects
                '*_z' and '*_missing' columns at fit_predict time.
            target_col: Continuous forward return target column (default: 'fwd_ret_5d').
            dropna_features: Controls dropping rows with NaN feature values before CV.
            early_stopping_rounds: Validation L2 early stopping rounds for LGBMRegressor
                (default: 50; set None to disable).
        """
        self.estimator: BaseEstimator = (
            estimator
            if estimator is not None
            else lgb.LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=8,
                min_child_samples=250,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                objective="regression",
                random_state=42,
                verbosity=-1,
            )
        )
        self.cv_splitter: Any = (
            cv_splitter if cv_splitter is not None else PurgedWalkForwardCV(purge_days=6)
        )
        self.feature_cols: Optional[list[str]] = (
            list(feature_cols) if feature_cols is not None else None
        )
        self.target_col = target_col
        self.dropna_features = dropna_features
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_holdout_days = early_stopping_holdout_days
        self.holdout_purge_days = int(holdout_purge_days)

        self.fold_models_: list[BaseEstimator] = []
        self.feature_cols_: list[str] = []
        self.best_iterations_: list[int] = []
        self.leaf_diagnostics_: list[dict[str, Any]] = []

    @staticmethod
    def _normalize_panel(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure df is sorted and MultiIndexed by ['date', 'permno']."""
        if isinstance(df.index, pd.MultiIndex) and {"date", "permno"}.issubset(
            set(df.index.names)
        ):
            panel = df.reset_index()
        elif {"date", "permno"}.issubset(set(df.columns)):
            panel = df.copy()
        else:
            raise ValueError(
                "Input DataFrame must contain ['date', 'permno'] as MultiIndex levels or columns."
            )

        panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
        panel["permno"] = pd.to_numeric(panel["permno"], errors="coerce")
        panel = panel.dropna(subset=["date", "permno"]).copy()
        panel["permno"] = panel["permno"].astype("int64")
        return panel.set_index(["date", "permno"]).sort_index()

    def _resolve_features(self, panel: pd.DataFrame) -> list[str]:
        if self.feature_cols is not None:
            missing = [c for c in self.feature_cols if c not in panel.columns]
            if missing:
                raise ValueError(f"Missing feature columns in DataFrame: {missing}")
            return list(self.feature_cols)

        z_cols = [c for c in panel.columns if c.endswith("_z")]
        miss_cols = [c for c in panel.columns if c.endswith("_missing")]
        auto_cols = z_cols + miss_cols
        if not auto_cols:
            raise ValueError(
                "No '*_z' or '*_missing' feature columns found in DataFrame; pass feature_cols explicitly."
            )
        return auto_cols

    def _prepare_clean_panel(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        panel = self._normalize_panel(df)
        if self.target_col not in panel.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in DataFrame.")

        features = self._resolve_features(panel)
        self.feature_cols_ = features

        clean_panel = panel.dropna(subset=[self.target_col]).copy()
        drop_feat_nans = (
            self.dropna_features
            if self.dropna_features is not None
            else not isinstance(self.estimator, lgb.LGBMRegressor)
        )
        if drop_feat_nans:
            clean_panel = clean_panel.dropna(subset=features)
        else:
            clean_panel = clean_panel[clean_panel[features].notna().any(axis=1)]

        if clean_panel.empty:
            raise ValueError("No valid training/validation rows remain after filtering NaNs.")
        return clean_panel, features

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run expanding purged walk-forward cross-validation and collect OOF predictions."""
        clean_panel, features = self._prepare_clean_panel(df)

        self.fold_models_ = []
        self.best_iterations_ = []
        self.leaf_diagnostics_ = []
        fold_outputs: list[pd.DataFrame] = []

        for fold_num, (train_idx, val_idx) in enumerate(
            self.cv_splitter.split(clean_panel), start=1
        ):
            train_slice = clean_panel.iloc[train_idx]
            val_slice = clean_panel.iloc[val_idx]

            X_train = train_slice[features]
            y_train = train_slice[self.target_col].astype("float64")
            X_val = val_slice[features]
            y_val = val_slice[self.target_col].astype("float64")

            fold_model = clone(self.estimator)
            if isinstance(fold_model, lgb.LGBMRegressor) and self.early_stopping_rounds is not None:
                X_fit, y_fit, X_stop, y_stop = X_train, y_train, X_val, y_val
                if self.early_stopping_holdout_days:
                    # Stop on the last H training dates (purged from the rest), never on the scored fold.
                    t_dates = train_slice.index.get_level_values("date")
                    u = pd.DatetimeIndex(np.sort(t_dates.unique()))
                    H, P = int(self.early_stopping_holdout_days), self.holdout_purge_days
                    if len(u) <= H + P + 1:
                        raise ValueError(f"Fold {fold_num}: too few training dates for a {H}-day early-stopping slice.")
                    fit_mask = np.asarray(t_dates <= u[len(u) - H - P - 1])
                    stop_mask = np.asarray(t_dates >= u[len(u) - H])
                    X_fit, y_fit = X_train[fit_mask], y_train[fit_mask]
                    X_stop, y_stop = X_train[stop_mask], y_train[stop_mask]
                fold_model.fit(
                    X_fit,
                    y_fit,
                    eval_X=X_stop,
                    eval_y=y_stop,
                    eval_metric="l2",
                    callbacks=[
                        lgb.early_stopping(
                            stopping_rounds=int(self.early_stopping_rounds),
                            verbose=False,
                        )
                    ],
                )
                best_iter = getattr(fold_model, "best_iteration_", None)
                if best_iter is not None and best_iter > 0:
                    self.best_iterations_.append(int(best_iter))
                else:
                    self.best_iterations_.append(int(fold_model.get_params().get("n_estimators", 100)))
            else:
                fold_model.fit(X_train, y_train)

            preds = np.asarray(fold_model.predict(X_val), dtype="float64")
            if isinstance(fold_model, lgb.LGBMRegressor):
                diag = compute_leaf_concentration_diagnostic(fold_model, X_val)
                diag["fold"] = fold_num
                self.leaf_diagnostics_.append(diag)

            self.fold_models_.append(fold_model)
            fold_outputs.append(
                pd.DataFrame(
                    {
                        "pred": preds,
                        "actual": y_val.to_numpy(dtype="float64"),
                        "fold": np.full(len(val_slice), fold_num, dtype="int64"),
                    },
                    index=val_slice.index,
                )
            )

        results_df = pd.concat(fold_outputs).sort_index()
        results_df["predicted_rank"] = (
            results_df.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        return results_df

    @staticmethod
    def _compute_daily_spearman_ic(results_df: pd.DataFrame) -> pd.Series:
        """Compute daily cross-sectional Spearman IC vectorially with zero-variance protection."""
        valid = results_df[["pred", "actual"]].dropna()
        if valid.empty:
            return pd.Series(dtype="float64", name="daily_ic")

        r_pred = valid.groupby(level="date", sort=False)["pred"].rank(method="average")
        r_actual = valid.groupby(level="date", sort=False)["actual"].rank(method="average")

        dp = r_pred - r_pred.groupby(level="date", sort=False).transform("mean")
        da = r_actual - r_actual.groupby(level="date", sort=False).transform("mean")

        cov = (dp * da).groupby(level="date", sort=False).sum()
        denom = np.sqrt(
            (dp**2).groupby(level="date", sort=False).sum()
            * (da**2).groupby(level="date", sort=False).sum()
        )
        daily_ic = (cov / denom.where(denom > 1e-12)).sort_index()
        daily_ic.name = "daily_ic"
        return daily_ic

    def evaluate_ic(self, results_df: pd.DataFrame) -> dict[str, Any]:
        """Compute daily Spearman rank IC series, fold breakdown, and summary statistics."""
        if not isinstance(results_df.index, pd.MultiIndex) or "date" not in results_df.index.names:
            results_df = self._normalize_panel(results_df)

        missing = [c for c in ("pred", "actual") if c not in results_df.columns]
        if missing:
            raise ValueError(f"results_df is missing required columns: {missing}")

        daily_ic = self._compute_daily_spearman_ic(results_df)
        valid_ic = daily_ic.dropna()

        if valid_ic.empty:
            summary: dict[str, Any] = {
                "daily_ic": daily_ic,
                "mean_ic": float("nan"),
                "std_ic": float("nan"),
                "icir": float("nan"),
                "positive_ic_ratio": float("nan"),
                "n_valid_dates": 0,
            }
        else:
            mean_ic = float(valid_ic.mean())
            std_ic = float(valid_ic.std(ddof=1)) if len(valid_ic) > 1 else float("nan")
            icir = (
                mean_ic / std_ic
                if np.isfinite(std_ic) and std_ic > 0.0
                else float("nan")
            )
            pos_ratio = float((valid_ic > 0.0).mean())
            summary = {
                "daily_ic": daily_ic,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "icir": icir,
                "positive_ic_ratio": pos_ratio,
                "n_valid_dates": int(len(valid_ic)),
            }

        if "fold" in results_df.columns:
            fold_rows = []
            for fold_id, fold_df in results_df.groupby("fold", sort=True):
                fold_daily = self._compute_daily_spearman_ic(fold_df).dropna()
                f_mean = float(fold_daily.mean()) if not fold_daily.empty else float("nan")
                f_std = float(fold_daily.std(ddof=1)) if len(fold_daily) > 1 else float("nan")
                f_icir = (
                    f_mean / f_std if np.isfinite(f_std) and f_std > 0.0 else float("nan")
                )
                f_pos = float((fold_daily > 0.0).mean()) if not fold_daily.empty else float("nan")
                fold_rows.append(
                    {
                        "fold": int(fold_id),
                        "mean_ic": f_mean,
                        "std_ic": f_std,
                        "icir": f_icir,
                        "positive_ic_ratio": f_pos,
                        "n_valid_dates": int(len(fold_daily)),
                    }
                )
            summary["fold_metrics"] = pd.DataFrame(fold_rows)

        return summary

    def get_out_of_fold_predictions(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Return cleaned out-of-fold predictions with cross-sectional percentile ranks."""
        panel = (
            results_df.copy()
            if isinstance(results_df.index, pd.MultiIndex)
            and list(results_df.index.names) == ["date", "permno"]
            else self._normalize_panel(results_df)
        )
        missing = [c for c in ("pred", "actual") if c not in panel.columns]
        if missing:
            raise ValueError(f"results_df is missing required columns: {missing}")

        cleaned = panel.dropna(subset=["pred", "actual"]).sort_index().copy()
        cleaned["predicted_rank"] = (
            cleaned.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        return cleaned


class ConstrainedLightGBMTuner:
    """Constrained grid search for LightGBM Regressor over the 4 expanding dev folds."""

    DEFAULT_DEPTH_LEAVES: dict[int, tuple[int, ...]] = {
        2: (3, 4),
        3: (4, 6, 7, 8),
        4: (7, 10, 14),
    }
    DEFAULT_MIN_CHILD_SAMPLES: tuple[int, ...] = (250, 500, 1000)
    DEFAULT_LEARNING_RATES: tuple[float, ...] = (0.01, 0.03, 0.05)

    def __init__(
        self,
        depth_leaves_grid: Optional[dict[int, Sequence[int]]] = None,
        min_child_samples_grid: Sequence[int] = DEFAULT_MIN_CHILD_SAMPLES,
        learning_rate_grid: Sequence[float] = DEFAULT_LEARNING_RATES,
        n_estimators: int = 1000,
        early_stopping_rounds: int = 50,
        early_stopping_holdout_days: Optional[int] = None,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        colsample_bytree: float = 0.8,
        feature_cols: Optional[Sequence[str]] = None,
        target_col: str = "fwd_ret_5d",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        raw_grid = depth_leaves_grid if depth_leaves_grid is not None else self.DEFAULT_DEPTH_LEAVES
        validated_grid: dict[int, tuple[int, ...]] = {}
        for depth, leaves_seq in raw_grid.items():
            d = int(depth)
            if d not in (2, 3, 4):
                raise ValueError(f"max_depth must be in {{2, 3, 4}}; got {d}.")
            max_allowed = 2**d
            leaves_tuple = tuple(int(lv) for lv in leaves_seq)
            for lv in leaves_tuple:
                if lv < 2 or lv > max_allowed:
                    raise ValueError(
                        f"num_leaves ({lv}) must satisfy 2 <= num_leaves <= 2^max_depth ({max_allowed})."
                    )
            validated_grid[d] = leaves_tuple

        self.depth_leaves_grid = validated_grid
        self.min_child_samples_grid = tuple(int(m) for m in min_child_samples_grid)
        self.learning_rate_grid = tuple(float(lr) for lr in learning_rate_grid)
        self.n_estimators = int(n_estimators)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.early_stopping_holdout_days = early_stopping_holdout_days
        self.subsample = float(subsample)
        self.subsample_freq = int(subsample_freq)
        self.colsample_bytree = float(colsample_bytree)
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.target_col = target_col
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)

        self.tuning_results_: pd.DataFrame = pd.DataFrame()
        self.best_params_: dict[str, Any] = {}
        self.best_n_estimators_: int = 0
        self.best_ic_summary_: dict[str, Any] = {}
        self.dev_oof_predictions_: pd.DataFrame = pd.DataFrame()
        self.best_leaf_diagnostics_: list[dict[str, Any]] = []
        self.feature_cols_: list[str] = []

    def iter_param_candidates(self) -> list[dict[str, Any]]:
        """Enumerate all constrained hyperparameter tuples."""
        candidates: list[dict[str, Any]] = []
        for max_depth, leaves_tuple in sorted(self.depth_leaves_grid.items()):
            for num_leaves in leaves_tuple:
                for min_child in self.min_child_samples_grid:
                    for lr in self.learning_rate_grid:
                        candidates.append(
                            {
                                "max_depth": max_depth,
                                "num_leaves": num_leaves,
                                "min_child_samples": min_child,
                                "learning_rate": lr,
                                "subsample": self.subsample,
                                "subsample_freq": self.subsample_freq,
                                "colsample_bytree": self.colsample_bytree,
                            }
                        )
        return candidates

    def tune(
        self,
        df: pd.DataFrame,
        splitter: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Run constrained LightGBM grid search on dev folds selecting by mean OOS daily Spearman IC."""
        cv = splitter if splitter is not None else ResearchScheduleSplitter()
        candidates = self.iter_param_candidates()
        if not candidates:
            raise ValueError("No hyperparameter candidates in grid.")

        rows: list[dict[str, Any]] = []
        best_score = -np.inf
        best_oof = pd.DataFrame()
        best_ic: dict[str, Any] = {}
        best_params: dict[str, Any] = {}
        best_n_est = self.n_estimators
        best_diags: list[dict[str, Any]] = []
        best_features: list[str] = []

        for params in candidates:
            estimator = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=params["learning_rate"],
                max_depth=params["max_depth"],
                num_leaves=params["num_leaves"],
                min_child_samples=params["min_child_samples"],
                subsample=params["subsample"],
                subsample_freq=params["subsample_freq"],
                colsample_bytree=params["colsample_bytree"],
                objective="regression",
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbosity=-1,
            )
            engine = WalkForwardModelEngine(
                estimator=estimator,
                cv_splitter=cv,
                feature_cols=self.feature_cols,
                target_col=self.target_col,
                early_stopping_rounds=self.early_stopping_rounds,
                early_stopping_holdout_days=self.early_stopping_holdout_days,
            )
            oof = engine.fit_predict(df)
            ic_summary = engine.evaluate_ic(oof)
            mean_ic = float(ic_summary["mean_ic"])
            med_best_iter = (
                max(1, int(round(float(np.median(engine.best_iterations_)))))
                if engine.best_iterations_
                else self.n_estimators
            )

            max_single_share = (
                max(d["max_single_stock_share"] for d in engine.leaf_diagnostics_)
                if engine.leaf_diagnostics_
                else float("nan")
            )
            min_uniq_permnos = (
                min(d["min_unique_permnos_per_leaf"] for d in engine.leaf_diagnostics_)
                if engine.leaf_diagnostics_
                else 0
            )

            rows.append(
                {
                    **params,
                    "mean_ic": mean_ic,
                    "icir": float(ic_summary["icir"]),
                    "positive_ic_ratio": float(ic_summary["positive_ic_ratio"]),
                    "median_best_iteration": med_best_iter,
                    "max_single_stock_leaf_share": max_single_share,
                    "min_unique_permnos_per_leaf": min_uniq_permnos,
                }
            )

            if np.isfinite(mean_ic) and mean_ic > best_score:
                best_score = mean_ic
                best_oof = oof
                best_ic = ic_summary
                best_params = dict(params)
                best_n_est = med_best_iter
                best_diags = list(engine.leaf_diagnostics_)
                best_features = list(engine.feature_cols_)

        if not best_params:
            raise ValueError("All hyperparameter candidates produced NaN mean OOS daily Spearman IC.")

        self.tuning_results_ = pd.DataFrame(rows).sort_values(
            ["mean_ic", "icir"], ascending=[False, False]
        ).reset_index(drop=True)
        self.best_params_ = best_params
        self.best_n_estimators_ = best_n_est
        self.best_ic_summary_ = best_ic
        self.dev_oof_predictions_ = best_oof
        self.best_leaf_diagnostics_ = best_diags
        self.feature_cols_ = best_features

        return {
            "best_params": self.best_params_,
            "best_n_estimators": self.best_n_estimators_,
            "best_ic_summary": self.best_ic_summary_,
            "dev_oof_predictions": self.dev_oof_predictions_,
            "leaf_diagnostics": self.best_leaf_diagnostics_,
            "tuning_results": self.tuning_results_,
        }

    def fit_frozen_and_predict(
        self,
        df: pd.DataFrame,
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
    ) -> dict[str, Any]:
        """Refit frozen best hyperparameters on train_idx and predict on quarantined eval_idx."""
        if not self.best_params_:
            raise RuntimeError("Call tune() before fit_frozen_and_predict().")

        panel = WalkForwardModelEngine._normalize_panel(df)
        features = self.feature_cols_ or WalkForwardModelEngine(
            feature_cols=self.feature_cols, target_col=self.target_col
        )._resolve_features(panel)

        train_slice = panel.iloc[train_idx].dropna(subset=[self.target_col])
        eval_slice = panel.iloc[eval_idx]

        model = lgb.LGBMRegressor(
            n_estimators=self.best_n_estimators_,
            learning_rate=self.best_params_["learning_rate"],
            max_depth=self.best_params_["max_depth"],
            num_leaves=self.best_params_["num_leaves"],
            min_child_samples=self.best_params_["min_child_samples"],
            subsample=self.best_params_["subsample"],
            subsample_freq=self.best_params_["subsample_freq"],
            colsample_bytree=self.best_params_["colsample_bytree"],
            objective="regression",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=-1,
        )
        model.fit(
            train_slice[features],
            train_slice[self.target_col].astype("float64"),
        )

        preds = np.asarray(model.predict(eval_slice[features]), dtype="float64")
        out_df = pd.DataFrame(
            {
                "pred": preds,
                "actual": pd.to_numeric(eval_slice[self.target_col], errors="coerce").to_numpy(
                    dtype="float64"
                ),
            },
            index=eval_slice.index,
        )
        out_df["predicted_rank"] = (
            out_df.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        leaf_diag = compute_leaf_concentration_diagnostic(model, eval_slice[features])
        ic_summary = WalkForwardModelEngine(target_col=self.target_col).evaluate_ic(out_df)

        return {
            "model": model,
            "predictions": out_df,
            "ic_summary": ic_summary,
            "leaf_diagnostic": leaf_diag,
        }


class RidgeTuner:
    """Alpha tuner for Ridge Regression across the 4 expanding development folds."""

    DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)

    def __init__(
        self,
        alphas: Sequence[float] = DEFAULT_ALPHAS,
        feature_cols: Optional[Sequence[str]] = None,
        target_col: str = "fwd_ret_5d",
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        if not self.alphas or any(a <= 0.0 for a in self.alphas):
            raise ValueError("alphas must be a non-empty sequence of positive floats.")
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.target_col = target_col

        self.tuning_results_: pd.DataFrame = pd.DataFrame()
        self.best_alpha_: Optional[float] = None
        self.best_ic_summary_: dict[str, Any] = {}
        self.dev_oof_predictions_: pd.DataFrame = pd.DataFrame()
        self.feature_cols_: list[str] = []

    def tune(
        self,
        df: pd.DataFrame,
        splitter: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Tune Ridge alpha on dev folds maximizing mean OOS daily Spearman IC."""
        cv = splitter if splitter is not None else ResearchScheduleSplitter()

        rows: list[dict[str, Any]] = []
        best_score = -np.inf
        best_alpha: Optional[float] = None
        best_oof = pd.DataFrame()
        best_ic: dict[str, Any] = {}
        best_features: list[str] = []

        for alpha in self.alphas:
            engine = WalkForwardModelEngine(
                estimator=Ridge(alpha=alpha),
                cv_splitter=cv,
                feature_cols=self.feature_cols,
                target_col=self.target_col,
                early_stopping_rounds=None,
            )
            oof = engine.fit_predict(df)
            ic_summary = engine.evaluate_ic(oof)
            mean_ic = float(ic_summary["mean_ic"])

            rows.append(
                {
                    "alpha": alpha,
                    "mean_ic": mean_ic,
                    "icir": float(ic_summary["icir"]),
                    "positive_ic_ratio": float(ic_summary["positive_ic_ratio"]),
                }
            )
            if np.isfinite(mean_ic) and mean_ic > best_score:
                best_score = mean_ic
                best_alpha = alpha
                best_oof = oof
                best_ic = ic_summary
                best_features = list(engine.feature_cols_)

        if best_alpha is None:
            raise ValueError("All Ridge alpha candidates produced NaN mean OOS daily Spearman IC.")

        self.tuning_results_ = pd.DataFrame(rows).sort_values(
            ["mean_ic", "icir"], ascending=[False, False]
        ).reset_index(drop=True)
        self.best_alpha_ = best_alpha
        self.best_ic_summary_ = best_ic
        self.dev_oof_predictions_ = best_oof
        self.feature_cols_ = best_features

        return {
            "best_alpha": self.best_alpha_,
            "best_ic_summary": self.best_ic_summary_,
            "dev_oof_predictions": self.dev_oof_predictions_,
            "tuning_results": self.tuning_results_,
        }

    def fit_frozen_and_predict(
        self,
        df: pd.DataFrame,
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
    ) -> dict[str, Any]:
        """Refit Ridge with frozen best_alpha_ on train_idx and predict on eval_idx."""
        if self.best_alpha_ is None:
            raise RuntimeError("Call tune() before fit_frozen_and_predict().")

        panel = WalkForwardModelEngine._normalize_panel(df)
        features = self.feature_cols_ or WalkForwardModelEngine(
            feature_cols=self.feature_cols, target_col=self.target_col
        )._resolve_features(panel)

        train_slice = panel.iloc[train_idx].dropna(subset=[self.target_col] + features)
        eval_slice = panel.iloc[eval_idx].dropna(subset=features)

        model = Ridge(alpha=self.best_alpha_)
        model.fit(
            train_slice[features],
            train_slice[self.target_col].astype("float64"),
        )
        preds = np.asarray(model.predict(eval_slice[features]), dtype="float64")
        out_df = pd.DataFrame(
            {
                "pred": preds,
                "actual": pd.to_numeric(eval_slice[self.target_col], errors="coerce").to_numpy(
                    dtype="float64"
                ),
            },
            index=eval_slice.index,
        )
        out_df["predicted_rank"] = (
            out_df.groupby(level="date", sort=False)["pred"]
            .rank(pct=True)
            .astype("float64")
        )
        ic_summary = WalkForwardModelEngine(target_col=self.target_col).evaluate_ic(out_df)

        return {
            "model": model,
            "predictions": out_df,
            "ic_summary": ic_summary,
        }
