"""Service-mix-adjusted clinic pricing profiles.

The naive approach — rank clinics by their median price — measures case mix,
not pricing. A clinic doing cardiac surgery will top that ranking regardless of
whether its individual prices are high or low, and a laboratory will sit at the
bottom. Such a ranking is worse than useless because it looks meaningful.

Method
------
1. Fit a **clinic-blind** model: the same architecture and features as the
   production model, but with ``clinic`` removed from the feature set. Its
   prediction is "what the market charges for this service, in this region, in
   this category", with no knowledge of who is offering it.
2. For each listing compute the log residual
   ``log1p(actual) - log1p(market expectation)``.
3. Aggregate residuals per clinic with the **median**, which is robust to the
   handful of extreme listings most clinics have.
4. Exponentiate: ``exp(median residual) - 1`` is the clinic's typical
   multiplicative premium or discount against comparable market observations.

Because the model already conditions on service, region and category, this
statistic answers "does this clinic price *the same kind of work* above or
below the market" rather than "does this clinic do expensive work".

Uncertainty and honesty
-----------------------
A bootstrap confidence interval accompanies every estimate, and clinics with
too few listings are reported as ``insufficient_data`` rather than given a
misleadingly precise number. The output is explicitly a *pricing profile*, not
a quality or fairness ranking: the model cannot see equipment, staff
seniority, case complexity or what is bundled into a price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, get_logger

log = get_logger(__name__)

MIN_LISTINGS = 25
N_BOOTSTRAP = 400


def compute_residuals(y_true: np.ndarray, y_pred_log: np.ndarray) -> np.ndarray:
    """Log-scale residuals against a clinic-blind market expectation."""
    return np.log1p(np.asarray(y_true, float)) - np.asarray(y_pred_log, float)


def _bootstrap_ci(
    values: np.ndarray, *, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_SEED
) -> tuple[float, float]:
    """Percentile bootstrap CI for the median of a residual vector."""
    rng = np.random.default_rng(seed)
    if len(values) < 3:
        return float("nan"), float("nan")
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    meds = np.median(draws, axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def clinic_profiles(
    df: pd.DataFrame,
    residuals: np.ndarray,
    *,
    min_listings: int = MIN_LISTINGS,
) -> pd.DataFrame:
    """Build the per-clinic pricing profile table.

    Returns
    -------
    pd.DataFrame
        One row per clinic with ``premium_pct`` (positive = prices above
        comparable market observations), a bootstrap CI, sample size, and a
        ``status`` of ``ok`` or ``insufficient_data``.
    """
    work = pd.DataFrame({
        "clinic": df["clinic"].to_numpy(),
        "region": df["region"].to_numpy(),
        "resid": np.asarray(residuals, float),
    })
    work = work[np.isfinite(work["resid"])]

    rows = []
    for clinic, grp in work.groupby("clinic", sort=False):
        r = grp["resid"].to_numpy()
        n = len(r)
        med = float(np.median(r))
        if n >= min_listings:
            lo, hi = _bootstrap_ci(r)
            status = "ok"
        else:
            lo = hi = float("nan")
            status = "insufficient_data"
        rows.append({
            "clinic": clinic,
            "region": grp["region"].mode().iloc[0] if len(grp["region"].mode()) else None,
            "n_listings": n,
            "median_log_residual": med,
            "premium_pct": float((np.exp(med) - 1) * 100),
            "ci_low_pct": float((np.exp(lo) - 1) * 100) if np.isfinite(lo) else np.nan,
            "ci_high_pct": float((np.exp(hi) - 1) * 100) if np.isfinite(hi) else np.nan,
            "status": status,
        })

    out = pd.DataFrame(rows).sort_values("premium_pct", ascending=False)
    # A profile is only called significant when its CI excludes zero.
    out["significant"] = (
        (out["ci_low_pct"] > 0) | (out["ci_high_pct"] < 0)
    ).fillna(False)
    log.info("clinic profiles: %d clinics, %d with >= %d listings, %d significant",
             len(out), int((out["status"] == "ok").sum()), min_listings,
             int(out["significant"].sum()))
    return out.reset_index(drop=True)


def region_profiles(df: pd.DataFrame, residuals: np.ndarray) -> pd.DataFrame:
    """Regional pricing profile, always reported with sample sizes.

    Tashkent supplies ~86% of observations, so every non-Tashkent figure rests
    on a thin sample. Sample counts are part of the output, not a footnote, and
    no national claim is derivable from this table.
    """
    work = pd.DataFrame({
        "region": df["region"].to_numpy(),
        "clinic": df["clinic"].to_numpy(),
        "resid": np.asarray(residuals, float),
    })
    work = work[np.isfinite(work["resid"])]
    g = work.groupby("region")
    out = pd.DataFrame({
        "n_listings": g.size(),
        "n_clinics": g["clinic"].nunique(),
        "median_log_residual": g["resid"].median(),
    })
    out["premium_pct"] = (np.exp(out["median_log_residual"]) - 1) * 100
    out["share_of_data_pct"] = out["n_listings"] / out["n_listings"].sum() * 100
    return out.sort_values("n_listings", ascending=False).reset_index()
