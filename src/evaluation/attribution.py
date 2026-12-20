"""Factor attribution: regress daily strategy returns on Fama-French + momentum factors.

Descriptive only. These regressions are not part of any pre-specified hypothesis family.
Standard errors are Newey-West HAC with Bartlett weights, matching src/evaluation/fdr.py.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_FACTORS: tuple[str, ...] = ("mktrf", "smb", "hml", "umd")


def hac_ols(y: np.ndarray, X: np.ndarray, max_lags: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS coefficients, Newey-West (Bartlett) standard errors and R^2. X must include a constant."""
    y = np.asarray(y, dtype="float64")
    X = np.asarray(X, dtype="float64")
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Need more observations ({n}) than regressors ({k}).")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for lag in range(1, min(max_lags, n - 1) + 1):
        w = 1.0 - lag / (max_lags + 1.0)
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(e @ e) / tss if tss > 0 else float("nan")
    return beta, se, r2


def factor_regression(
    returns: pd.Series,
    factors: pd.DataFrame,
    factor_cols: Sequence[str] = DEFAULT_FACTORS,
    max_lags: int = 5,
    trading_days_per_year: int = 252,
    rf: Optional[pd.Series] = None,
) -> dict[str, float]:
    """Regress one daily return series on factor returns (subtracting rf first if given)."""
    f = factors.copy()
    if "date" in f.columns:
        f = f.set_index("date")
    f.index = pd.to_datetime(f.index).astype("datetime64[ns]")
    cols = [c for c in factor_cols if c in f.columns]
    if not cols:
        raise ValueError(f"None of the factor columns {list(factor_cols)} are available.")
    y = pd.to_numeric(returns, errors="coerce").astype("float64")
    y.index = pd.to_datetime(y.index).astype("datetime64[ns]")
    if rf is not None:
        r = pd.to_numeric(rf, errors="coerce")
        r.index = pd.to_datetime(r.index).astype("datetime64[ns]")
        y = y - r.reindex(y.index)
    joint = pd.concat([y.rename("_y"), f[cols]], axis=1, join="inner").dropna()
    X = np.column_stack([np.ones(len(joint)), joint[cols].to_numpy(dtype="float64")])
    beta, se, r2 = hac_ols(joint["_y"].to_numpy(), X, max_lags=max_lags)
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    out: dict[str, float] = {
        "n_obs": float(len(joint)),
        "alpha_daily": float(beta[0]),
        "alpha_annualized": float(beta[0] * trading_days_per_year),
        "alpha_t_stat": float(t[0]),
        "alpha_p_two_sided": float(2.0 * norm.sf(abs(t[0]))),
        "r_squared": float(r2),
    }
    for i, c in enumerate(cols, start=1):
        out[f"beta_{c}"] = float(beta[i])
        out[f"t_{c}"] = float(t[i])
    return out
