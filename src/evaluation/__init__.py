"""Portfolio evaluation, risk attribution, bootstrap, and FDR inference modules."""

from src.evaluation import alphalens_adapter, bootstrap, fdr, metrics
from src.evaluation.alphalens_adapter import AlphalensAdapter
from src.evaluation.bootstrap import CircularBlockBootstrap
from src.evaluation.fdr import (
    MultipleTestingEvaluator,
    PRE_SPECIFIED_HYPOTHESES,
    benjamini_hochberg,
    benjamini_yekutieli,
    compute_newey_west_hac_se,
)
from src.evaluation.metrics import (
    PerformanceAttribution,
    compute_drawdowns,
    compute_excess_returns,
    compute_risk_ratios,
)

__all__ = [
    "AlphalensAdapter",
    "CircularBlockBootstrap",
    "MultipleTestingEvaluator",
    "PRE_SPECIFIED_HYPOTHESES",
    "PerformanceAttribution",
    "alphalens_adapter",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "bootstrap",
    "compute_drawdowns",
    "compute_excess_returns",
    "compute_newey_west_hac_se",
    "compute_risk_ratios",
    "fdr",
    "metrics",
]
