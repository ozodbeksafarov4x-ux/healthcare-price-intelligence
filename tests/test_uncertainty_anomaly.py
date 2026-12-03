"""Tests for conformal intervals, anomaly scoring and clinic profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.anomaly.detect import (
    ResidualAnomalyDetector,
    deviation_summary,
    robust_scale,
    service_iqr_flags,
)
from src.evaluation.metrics import evaluate, evaluate_log, interval_metrics, smape
from src.models.clinic_profile import clinic_profiles, compute_residuals
from src.models.conformal import SplitConformal


@pytest.fixture
def synthetic():
    """Predictions with a known log-residual spread of 0.30."""
    rng = np.random.default_rng(7)
    n = 4000
    true_log = rng.normal(12.0, 1.2, n)
    pred_log = true_log + rng.normal(0, 0.30, n)
    return np.expm1(true_log), pred_log


# --------------------------------------------------------------------------- #
# Conformal
# --------------------------------------------------------------------------- #

def test_conformal_achieves_nominal_coverage(synthetic):
    y, pred_log = synthetic
    cal, test = slice(0, 2000), slice(2000, None)
    c = SplitConformal(alpha=0.2, method="global").fit(y[cal], pred_log[cal])
    lo, hi = c.interval(pred_log[test])
    cov = interval_metrics(y[test], lo, hi)["coverage"]
    assert 75 <= cov <= 87, f"coverage {cov} far from nominal 80%"


def test_conformal_coverage_scales_with_alpha(synthetic):
    y, pred_log = synthetic
    cal, test = slice(0, 2000), slice(2000, None)
    coverages = []
    for alpha in (0.4, 0.2, 0.05):
        c = SplitConformal(alpha=alpha, method="global").fit(y[cal], pred_log[cal])
        lo, hi = c.interval(pred_log[test])
        coverages.append(interval_metrics(y[test], lo, hi)["coverage"])
    assert coverages[0] < coverages[1] < coverages[2]


def test_conformal_interval_is_multiplicative_and_positive(synthetic):
    y, pred_log = synthetic
    c = SplitConformal(alpha=0.2, method="global").fit(y[:2000], pred_log[:2000])
    lo, hi = c.interval(pred_log[2000:])
    assert (lo >= 0).all()
    assert (hi > lo).all()
    ratios = hi / np.maximum(lo, 1)
    assert np.std(ratios[np.isfinite(ratios)]) < 1e6


def test_conformal_rejects_tiny_calibration_set():
    with pytest.raises(ValueError):
        SplitConformal().fit(np.array([1e5] * 10), np.array([11.5] * 10))


def test_conformal_roundtrip_serialisation(synthetic):
    y, pred_log = synthetic
    c = SplitConformal(alpha=0.2, method="global").fit(y[:2000], pred_log[:2000])
    c2 = SplitConformal.from_dict(c.to_dict())
    a = c.interval(pred_log[2000:2100])
    b = c2.interval(pred_log[2000:2100])
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


# --------------------------------------------------------------------------- #
# Anomaly detection
# --------------------------------------------------------------------------- #

def test_robust_scale_ignores_outliers():
    clean = np.random.default_rng(0).normal(0, 1, 500)
    contaminated = np.concatenate([clean, np.full(25, 500.0)])
    _, s_clean = robust_scale(clean)
    _, s_dirty = robust_scale(contaminated)
    assert abs(s_clean - s_dirty) < 0.2, "MAD scale should resist contamination"
    assert np.std(contaminated) > 50, "std, by contrast, is destroyed"


def test_anomaly_flags_are_rare_on_calibration_data(synthetic):
    """Empirically calibrated thresholds must hit their target flag rates."""
    y, pred_log = synthetic
    d = ResidualAnomalyDetector().fit(y, pred_log)
    assert 8.0 <= d.config_.pct_moderate <= 12.0
    assert 1.5 <= d.config_.pct_high <= 3.5
    assert d.config_.pct_extreme <= 1.0


def test_nominal_thresholds_can_be_kept(synthetic):
    """With calibration disabled the classic 2/3/4 sigma cut-offs are used."""
    y, pred_log = synthetic
    d = ResidualAnomalyDetector(calibrate_thresholds=False).fit(y, pred_log)
    assert (d.config_.z_moderate, d.config_.z_high, d.config_.z_extreme) == (2.0, 3.0, 4.0)


def test_calibrated_thresholds_are_ordered(synthetic):
    y, pred_log = synthetic
    d = ResidualAnomalyDetector().fit(y, pred_log)
    assert d.config_.z_moderate < d.config_.z_high < d.config_.z_extreme


def test_anomaly_detects_a_planted_extreme_price(synthetic):
    y, pred_log = synthetic
    d = ResidualAnomalyDetector().fit(y[:2000], pred_log[:2000])
    planted_actual = np.array([np.expm1(pred_log[0] + 2.0)])   # ~7.4x expected
    z = d.score(planted_actual, np.array([pred_log[0]]))
    assert abs(z[0]) > d.config_.z_extreme
    assert d.label(z)[0] == "highly_unusual"


def test_anomaly_is_symmetric_for_underpricing(synthetic):
    """A suspiciously cheap listing must be flagged as readily as a dear one."""
    y, pred_log = synthetic
    d = ResidualAnomalyDetector().fit(y[:2000], pred_log[:2000])
    high = d.score(np.array([np.expm1(pred_log[0] + 1.5)]), np.array([pred_log[0]]))
    low = d.score(np.array([np.expm1(pred_log[0] - 1.5)]), np.array([pred_log[0]]))
    assert high[0] > 0 and low[0] < 0
    assert abs(abs(high[0]) - abs(low[0])) < 0.6


def test_anomaly_labels_are_non_judgemental():
    """No label may assert wrongdoing; the model cannot know that."""
    d = ResidualAnomalyDetector().fit(
        np.expm1(np.random.default_rng(1).normal(12, 1, 500)),
        np.random.default_rng(2).normal(12, 1, 500))
    labels = set(d.label(np.array([0, 2.5, 3.5, 50.0])))
    forbidden = {"overcharging", "overpriced", "unfair", "scam", "rip_off"}
    assert not (labels & forbidden)
    assert labels <= {"typical", "somewhat_unusual", "unusual", "highly_unusual"}


def test_anomaly_roundtrip_serialisation(synthetic):
    y, pred_log = synthetic
    d = ResidualAnomalyDetector().fit(y, pred_log)
    d2 = ResidualAnomalyDetector.from_dict(d.to_dict())
    assert np.allclose(d.score(y[:50], pred_log[:50]),
                       d2.score(y[:50], pred_log[:50]))


def test_service_iqr_is_undefined_for_sparse_services():
    df = pd.DataFrame({
        "price": [100.0, 110, 105, 1e6] + [200.0, 210],
        "service_canonical_id": ["a"] * 4 + ["b"] * 2,
    })
    flags = service_iqr_flags(df, min_obs=4)
    assert flags.iloc[4:].isna().all(), "sparse service must yield NA, not False"
    assert flags.iloc[:4].notna().all()


def test_deviation_summary():
    d = deviation_summary(900_000, 600_000)
    assert round(d["pct_deviation"]) == 50
    assert round(d["ratio"], 2) == 1.5


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def test_metrics_are_computed_on_the_price_scale():
    y = np.array([100_000.0, 200_000, 300_000])
    p = np.array([110_000.0, 190_000, 330_000])
    m = evaluate(y, p)
    # Absolute errors are 10k, 10k, 30k.
    assert round(m["mae"]) == 16_667
    assert round(m["median_ae"]) == 10_000
    assert m["n"] == 3


def test_log_metrics_report_multiplicative_accuracy():
    y = np.array([100_000.0] * 100)
    p = np.array([120_000.0] * 100)
    m = evaluate_log(y, p)
    assert m["within_1.25x"] == 100.0
    assert m["within_1.5x"] == 100.0


def test_smape_is_bounded():
    assert 0 <= smape(np.array([1.0, 1e8]), np.array([1e8, 1.0])) <= 200


def test_evaluate_handles_empty_input():
    m = evaluate(np.array([]), np.array([]))
    assert m["n"] == 0


# --------------------------------------------------------------------------- #
# Clinic profiles
# --------------------------------------------------------------------------- #

def test_clinic_profile_recovers_a_planted_premium():
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({
        "clinic": ["expensive"] * n + ["cheap"] * n,
        "region": ["г. Ташкент"] * (2 * n),
    })
    # +20% and -20% multiplicative offsets in log space.
    resid = np.concatenate([
        rng.normal(np.log(1.2), 0.1, n),
        rng.normal(np.log(0.8), 0.1, n),
    ])
    prof = clinic_profiles(df, resid).set_index("clinic")
    assert 15 < prof.loc["expensive", "premium_pct"] < 25
    assert -25 < prof.loc["cheap", "premium_pct"] < -15
    assert prof.loc["expensive", "significant"]


def test_clinic_profile_marks_thin_samples_insufficient():
    df = pd.DataFrame({"clinic": ["tiny"] * 5, "region": ["г. Ташкент"] * 5})
    prof = clinic_profiles(df, np.random.default_rng(0).normal(0, 0.1, 5))
    assert prof.iloc[0]["status"] == "insufficient_data"
    assert not prof.iloc[0]["significant"]


def test_compute_residuals_is_log_scale():
    y = np.array([np.expm1(12.0)])
    pred_log = np.array([11.0])
    assert np.allclose(compute_residuals(y, pred_log), [1.0])
