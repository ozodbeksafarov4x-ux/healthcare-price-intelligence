"""Statistical baselines with strictly in-fold target statistics.

Every baseline is a scikit-learn-style estimator whose ``fit`` sees only the
training fold. No median, mean or frequency used at prediction time is ever
computed from test data. This is the property the whole evaluation rests on: if
a baseline could peek, the ML models would be compared against an inflated
reference and the comparison would be meaningless.

Baselines are hierarchical with explicit fallback: a lookup that misses at the
most specific level falls back to progressively coarser levels, ending at the
global training median, which always exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import get_logger

log = get_logger(__name__)


class _BaseMedian:
    """Shared fallback machinery for the hierarchical median baselines."""

    #: Ordered list of column-tuples, most specific first.
    levels: list[list[str]] = []
    name: str = "baseline"

    def __init__(self, min_count: int = 1) -> None:
        self.min_count = min_count
        self.tables_: list[pd.Series] = []
        self.global_: float = np.nan

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_BaseMedian":
        df = X.copy()
        df["__y"] = np.asarray(y, float)
        self.global_ = float(df["__y"].median())
        self.tables_ = []
        for cols in self.levels:
            grp = df.groupby(cols, observed=True)["__y"]
            med = grp.median()
            cnt = grp.size()
            # A level is only trusted where it has enough support.
            self.tables_.append(med[cnt >= self.min_count])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = pd.Series(np.nan, index=X.index, dtype=float)
        for cols, table in zip(self.levels, self.tables_):
            if out.notna().all():
                break
            if table.empty:
                continue
            key = X[cols[0]] if len(cols) == 1 else pd.MultiIndex.from_frame(X[cols])
            mapped = pd.Series(
                table.reindex(key).to_numpy(), index=X.index, dtype=float)
            out = out.fillna(mapped)
        return out.fillna(self.global_).to_numpy()


class GlobalMedian(_BaseMedian):
    """Predict the training-fold median for every row. The floor of usefulness."""

    name = "baseline_global_median"
    levels = []


class CategoryMedian(_BaseMedian):
    """Median of the service's category, falling back to the global median."""

    name = "baseline_category_median"
    levels = [["category"]]


class RegionCategoryMedian(_BaseMedian):
    """Region x category median, falling back to category then global."""

    name = "baseline_region_category_median"
    levels = [["region", "category"], ["category"]]


class ServiceMedian(_BaseMedian):
    """Service median where the training fold supports it, else coarser levels.

    This is the baseline that matters most: it is what a competent analyst
    would do without any model, and it is very strong wherever a service has
    been seen before. Its weakness is precisely the project's central problem —
    it has nothing to say about a service it has never observed, which is why
    it collapses to the family/category level on the unseen-service split.
    """

    name = "baseline_service_median"
    levels = [
        ["service_canonical_id"],
        ["service_family"],
        ["region", "category"],
        ["category"],
    ]

    def __init__(self, min_count: int = 2) -> None:
        super().__init__(min_count=min_count)


class ServiceRegionMedian(_BaseMedian):
    """Service x region median with a deep fallback chain."""

    name = "baseline_service_region_median"
    levels = [
        ["service_canonical_id", "region"],
        ["service_canonical_id"],
        ["service_family", "region"],
        ["service_family"],
        ["region", "category"],
        ["category"],
    ]

    def __init__(self, min_count: int = 2) -> None:
        super().__init__(min_count=min_count)


ALL_BASELINES = [
    GlobalMedian,
    CategoryMedian,
    RegionCategoryMedian,
    ServiceMedian,
    ServiceRegionMedian,
]
