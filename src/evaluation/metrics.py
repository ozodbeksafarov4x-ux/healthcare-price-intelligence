"""Regression metrics reported in UZS.

All metrics are computed on the **original price scale**, never on the log
scale, even when a model is trained on ``log1p(price)``. A model that looks
excellent in log space can be mediocre in soms, and soms are what a user of the
application actually sees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(yt) & np.isfinite(yp)
    return yt[ok], yp[ok]


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent. Bounded, so heavy skew cannot explode it.

    Preferred over MAPE here because prices span 1e3..1e8 and plain MAPE is
    dominated by the cheapest observations.
    """
    yt, yp = _arrays(y_true, y_pred)
    denom = (np.abs(yt) + np.abs(yp)) / 2
    ok = denom > 0
    return float(np.mean(np.abs(yt[ok] - yp[ok]) / denom[ok]) * 100)


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Full metric set for one prediction vector.

    ``mae`` and ``median_ae`` are the headline numbers because they read
    directly in soms. ``r2`` is reported for comparability but is dominated by
    the extreme tail of this distribution and should not be read as the primary
    signal.
    """
    yt, yp = _arrays(y_true, y_pred)
    if len(yt) == 0:
        empty = {k: float("nan") for k in
                 ("mae", "rmse", "r2", "median_ae", "smape")}
        return {**empty, "n": 0}
    err = yt - yp
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "median_ae": float(np.median(np.abs(err))),
        "smape": smape(yt, yp),
        "n": int(len(yt)),
    }


def evaluate_log(y_true, y_pred) -> dict[str, float]:
    """Metrics in log space, useful for comparing multiplicative accuracy.

    ``log_rmse`` is roughly the typical multiplicative error: 0.30 means the
    prediction is typically within a factor of ``exp(0.30) ~= 1.35``.
    """
    yt, yp = _arrays(y_true, y_pred)
    ok = (yt > -1) & (yp > -1)
    lt, lp = np.log1p(yt[ok]), np.log1p(np.clip(yp[ok], 0, None))
    return {
        "log_mae": float(np.mean(np.abs(lt - lp))),
        "log_rmse": float(np.sqrt(np.mean((lt - lp) ** 2))),
        "within_1.25x": float(np.mean(np.abs(lt - lp) <= np.log(1.25)) * 100),
        "within_1.5x": float(np.mean(np.abs(lt - lp) <= np.log(1.5)) * 100),
        "within_2x": float(np.mean(np.abs(lt - lp) <= np.log(2.0)) * 100),
    }


def full_report(y_true, y_pred, **context) -> dict:
    """Combined scale and log metrics plus arbitrary context fields."""
    return {**context, **evaluate(y_true, y_pred), **evaluate_log(y_true, y_pred)}


def interval_metrics(y_true, lower, upper) -> dict[str, float]:
    """Coverage and width diagnostics for prediction intervals.

    ``coverage`` is the fraction of true prices inside the interval and should
    land near the nominal level. ``median_width_ratio`` expresses width
    multiplicatively (upper/lower), which is the interpretable quantity for a
    right-skewed target.
    """
    yt = np.asarray(y_true, float).ravel()
    lo = np.asarray(lower, float).ravel()
    hi = np.asarray(upper, float).ravel()
    ok = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    yt, lo, hi = yt[ok], lo[ok], hi[ok]
    if len(yt) == 0:
        return {"coverage": float("nan"), "median_width": float("nan"),
                "median_width_ratio": float("nan"), "n": 0}
    return {
        "coverage": float(np.mean((yt >= lo) & (yt <= hi)) * 100),
        "median_width": float(np.median(hi - lo)),
        "median_width_ratio": float(np.median(hi / np.maximum(lo, 1))),
        "n": int(len(yt)),
    }


def comparison_table(records: list[dict]) -> pd.DataFrame:
    """Tidy model-comparison table sorted by scenario then MAE."""
    df = pd.DataFrame(records)
    cols = [c for c in ("model", "scenario", "split", "target", "mae", "median_ae",
                        "rmse", "r2", "smape", "log_rmse", "within_1.5x", "n")
            if c in df.columns]
    df = df[cols + [c for c in df.columns if c not in cols]]
    if {"scenario", "mae"}.issubset(df.columns):
        df = df.sort_values(["scenario", "mae"])
    return df.reset_index(drop=True)
