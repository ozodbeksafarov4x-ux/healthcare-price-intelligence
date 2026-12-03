"""Anomaly detection over model residuals.

What this layer does and does not claim
---------------------------------------
It measures whether a listed price is *statistically unusual relative to
comparable observations in this dataset*. It does not, and cannot, establish
that a price is unfair, incorrect or excessive. A genuinely unusual price may
be entirely legitimate: newer equipment, a more experienced specialist, a more
complex case mix, bundled follow-up, or simply attributes the dataset does not
record. Every public-facing string in the application reflects that.

Three methods, compared rather than assumed
-------------------------------------------
``residual_robust``
    Deviation of the observed log price from the model's expectation, scaled by
    a robust (MAD-based) estimate of the residual spread. This is the primary
    method: it is the only one that conditions on what the service actually is,
    so it does not confuse "expensive service" with "unusual price".

``service_iqr``
    Classical Tukey fences on the log prices of the same canonical service.
    Purely local and model-free, but only defined where a service has enough
    observations, which is 21% of rows.

``isolation_forest``
    Multivariate outlier detection over the feature space. Included because it
    is the conventional choice, and reported honestly: it flags unusual
    *feature combinations*, which is a different question from unusual pricing,
    and the comparison shows the two disagree substantially.

Thresholds are calibrated from the empirical residual distribution, never
asserted. A fixed "20% deviation = anomaly" rule is explicitly rejected: a 20%
deviation is unremarkable for surgery and extreme for a standard blood panel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import get_logger

log = get_logger(__name__)

#: Scale factor making MAD a consistent estimator of sigma for normal data.
MAD_TO_SIGMA = 1.4826


@dataclass
class AnomalyConfig:
    """Calibrated thresholds, persisted with the model artifacts."""

    center: float
    scale: float
    z_moderate: float
    z_high: float
    z_extreme: float
    calibrated_on: int
    pct_moderate: float
    pct_high: float
    pct_extreme: float

    def to_dict(self) -> dict:
        return asdict(self)


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    """Median and MAD-based sigma of a residual vector.

    The median and MAD are used instead of the mean and standard deviation
    because the residual distribution itself contains the outliers we are
    trying to find; non-robust statistics would be inflated by them and would
    mask exactly the cases of interest.

    Examples
    --------
    >>> c, s = robust_scale(np.array([0.0, 0.1, -0.1, 0.05, -0.05, 9.0]))
    >>> round(c, 3), round(s, 3)
    (0.025, 0.111)
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0, 1.0
    center = float(np.median(v))
    mad = float(np.median(np.abs(v - center)))
    scale = mad * MAD_TO_SIGMA
    if scale <= 1e-9:
        scale = float(np.std(v)) or 1.0
    return center, scale


class ResidualAnomalyDetector:
    """Primary detector: robust z-score of the log-price residual.

    The score is ``(log1p(actual) - log1p(expected) - center) / scale``. It is
    signed, so an unusually *low* price is detected as readily as an unusually
    high one — a distinction that matters, since suspiciously cheap listings are
    often data errors rather than bargains.
    """

    #: Target proportion of listings falling into each label, used when
    #: thresholds are calibrated empirically.
    DEFAULT_RATES = (0.10, 0.025, 0.005)

    def __init__(
        self,
        z_moderate: float = 2.0,
        z_high: float = 3.0,
        z_extreme: float = 4.0,
        *,
        calibrate_thresholds: bool = True,
        target_rates: tuple[float, float, float] | None = None,
    ) -> None:
        self.z_moderate = z_moderate
        self.z_high = z_high
        self.z_extreme = z_extreme
        self.calibrate_thresholds = calibrate_thresholds
        self.target_rates = target_rates or self.DEFAULT_RATES
        self.config_: AnomalyConfig | None = None

    def fit(self, y_true: np.ndarray, y_pred_log: np.ndarray) -> "ResidualAnomalyDetector":
        """Calibrate the residual centre, scale and thresholds on held-out data.

        Thresholds default to *empirical quantiles* of ``|z|`` rather than the
        nominal Gaussian values 2/3/4. Measured on this data, log-price
        residuals are markedly heavier-tailed than a normal distribution: the
        nominal ``|z| >= 3`` rule flags about 5% of all listings, which is far
        too many to be actionable and would misrepresent a routine listing as
        noteworthy. Calibrating to target rates of 10% / 2.5% / 0.5% keeps the
        labels rare enough to mean something, and — importantly — makes the
        flag rate an explicit, documented choice rather than an accident of
        assuming normality.
        """
        resid = np.log1p(np.asarray(y_true, float)) - np.asarray(y_pred_log, float)
        resid = resid[np.isfinite(resid)]
        center, scale = robust_scale(resid)
        z = np.abs((resid - center) / scale)

        if self.calibrate_thresholds and len(z) >= 200:
            self.z_moderate, self.z_high, self.z_extreme = (
                float(np.quantile(z, 1 - r)) for r in self.target_rates)

        self.config_ = AnomalyConfig(
            center=center, scale=scale,
            z_moderate=self.z_moderate, z_high=self.z_high, z_extreme=self.z_extreme,
            calibrated_on=int(len(resid)),
            pct_moderate=float(np.mean(z >= self.z_moderate) * 100),
            pct_high=float(np.mean(z >= self.z_high) * 100),
            pct_extreme=float(np.mean(z >= self.z_extreme) * 100),
        )
        log.info("anomaly calibrated: center=%.4f scale=%.4f | flagged "
                 "moderate=%.2f%% high=%.2f%% extreme=%.2f%%",
                 center, scale, self.config_.pct_moderate,
                 self.config_.pct_high, self.config_.pct_extreme)
        return self

    def score(self, y_true: np.ndarray, y_pred_log: np.ndarray) -> np.ndarray:
        """Signed robust z-score of each observation's log residual."""
        c = self.config_
        assert c is not None, "call fit() first"
        resid = np.log1p(np.asarray(y_true, float)) - np.asarray(y_pred_log, float)
        return (resid - c.center) / c.scale

    def label(self, z: np.ndarray) -> np.ndarray:
        """Map z-scores to interpretable, deliberately non-judgemental labels."""
        c = self.config_
        assert c is not None
        a = np.abs(np.asarray(z, float))
        out = np.full(len(a), "typical", dtype=object)
        out[a >= c.z_moderate] = "somewhat_unusual"
        out[a >= c.z_high] = "unusual"
        out[a >= c.z_extreme] = "highly_unusual"
        return out

    def to_dict(self) -> dict:
        assert self.config_ is not None
        return self.config_.to_dict()

    @classmethod
    def from_dict(cls, d: dict) -> "ResidualAnomalyDetector":
        obj = cls(d["z_moderate"], d["z_high"], d["z_extreme"],
                  calibrate_thresholds=False)
        obj.config_ = AnomalyConfig(**d)
        return obj


def service_iqr_flags(
    df: pd.DataFrame, *, price_col: str = "price",
    service_col: str = "service_canonical_id", min_obs: int = 8, k: float = 1.5,
) -> pd.Series:
    """Tukey-fence outlier flags computed within each canonical service.

    Model-free comparator. Returns ``NA`` where a service has fewer than
    ``min_obs`` observations, which is the honest answer rather than a guess.
    """
    lp = np.log1p(df[price_col].to_numpy(float))
    work = pd.DataFrame({"s": df[service_col].to_numpy(), "lp": lp}, index=df.index)
    g = work.groupby("s")["lp"]
    q1, q3, n = g.transform("quantile", 0.25), g.transform("quantile", 0.75), g.transform("size")
    iqr = q3 - q1
    flag = (work["lp"] < q1 - k * iqr) | (work["lp"] > q3 + k * iqr)
    return flag.where(n >= min_obs, other=pd.NA)


def isolation_forest_scores(
    Z, *, contamination: float = 0.05, random_state: int = 42
) -> np.ndarray:
    """Isolation Forest anomaly scores over a feature matrix (higher = odder)."""
    from sklearn.ensemble import IsolationForest

    iso = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=random_state, n_jobs=-1,
    ).fit(Z)
    return -iso.score_samples(Z)


def deviation_summary(actual: float, expected: float) -> dict:
    """Human-readable deviation of an actual price from the expected price."""
    if expected <= 0:
        return {"pct_deviation": float("nan"), "ratio": float("nan")}
    return {
        "pct_deviation": float((actual - expected) / expected * 100),
        "ratio": float(actual / expected),
    }
