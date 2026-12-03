"""Split-conformal prediction intervals on the log-price scale.

Why conformal
-------------
Quantile regression would require training two extra models and its coverage is
only as good as the quantile estimates themselves. Split conformal prediction
gives a *distribution-free finite-sample coverage guarantee*: if the calibration
and test data are exchangeable, an interval built from the empirical quantile of
calibration residuals covers the truth at least ``1 - alpha`` of the time, with
no assumption about the residual distribution. For a target this skewed, not
having to assume normality is worth a great deal.

Why on the log scale
--------------------
Residuals in soms are wildly heteroscedastic: a 50,000 UZS error on a 90,000 UZS
consultation is enormous, on a 40,000,000 UZS operation it is negligible. On the
log scale the residual spread is far more nearly constant, so a single global
quantile is meaningful. Exponentiating back produces a *multiplicative* interval
(``[pred / k, pred * k]``), which is the natural shape for prices and matches
how people reason about them ("about 30% either way").

Normalized (locally adaptive) variant
-------------------------------------
A single global width ignores that some parts of the market are far more
predictable than others. The normalized variant divides each residual by an
estimate of local difficulty before taking the quantile, producing narrower
intervals for well-observed services and wider ones for sparse corners. Both
variants are fitted and their empirical coverage compared.

The interval is a statement about the observed market spread, not a guarantee
about any single clinic's price.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from src.config import get_logger

log = get_logger(__name__)


@dataclass
class ConformalCalibration:
    """Fitted conformal state, persisted alongside the model."""

    alpha: float
    q_global: float
    method: str
    n_calibration: int
    difficulty_bins: list | None = None
    q_by_bin: list | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class SplitConformal:
    """Split-conformal interval estimator over log-price residuals.

    Parameters
    ----------
    alpha:
        Miscoverage level; ``0.2`` targets 80% coverage.
    method:
        ``"global"`` for one width everywhere, ``"normalized"`` for widths that
        adapt to how well-observed a service is.
    """

    def __init__(self, alpha: float = 0.2, method: str = "normalized") -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.method = method
        self.calibration_: ConformalCalibration | None = None

    # ------------------------------------------------------------------ #

    @staticmethod
    def difficulty_score(X: pd.DataFrame, support: pd.Series | None = None) -> np.ndarray:
        """Heuristic local-difficulty signal: fewer comparable observations = harder.

        Uses the training-fold support count of the row's canonical service,
        falling back to its family. Values are log-compressed and inverted so
        that a large score means "little evidence available".
        """
        if support is None:
            return np.ones(len(X))
        n = X["service_canonical_id"].map(support).fillna(0.0).to_numpy(float)
        return 1.0 / np.log1p(1.0 + n)

    def fit(
        self,
        y_true: np.ndarray,
        y_pred_log: np.ndarray,
        *,
        difficulty: np.ndarray | None = None,
        n_bins: int = 5,
    ) -> "SplitConformal":
        """Calibrate on a held-out fold the model never saw.

        Parameters
        ----------
        y_true:
            True prices (original scale) of the calibration fold.
        y_pred_log:
            Model predictions for that fold on the ``log1p`` scale.
        difficulty:
            Optional per-row difficulty score for the normalized variant.
        """
        resid = np.abs(np.log1p(np.asarray(y_true, float)) - np.asarray(y_pred_log, float))
        resid = resid[np.isfinite(resid)]
        n = len(resid)
        if n < 50:
            raise ValueError(f"too few calibration points ({n}) for a stable quantile")

        # Finite-sample corrected quantile level.
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        q_global = float(np.quantile(resid, level))

        bins = q_by_bin = None
        if self.method == "normalized" and difficulty is not None:
            d = np.asarray(difficulty, float)[: len(resid)]
            edges = np.unique(np.quantile(d, np.linspace(0, 1, n_bins + 1)))
            if len(edges) >= 3:
                idx = np.clip(np.digitize(d, edges[1:-1]), 0, len(edges) - 2)
                qs = []
                for b in range(len(edges) - 1):
                    r = resid[idx == b]
                    if len(r) >= 30:
                        lvl = min(1.0, np.ceil((len(r) + 1) * (1 - self.alpha)) / len(r))
                        qs.append(float(np.quantile(r, lvl)))
                    else:
                        qs.append(q_global)
                bins, q_by_bin = edges.tolist(), qs
            else:
                log.warning("difficulty score too degenerate; falling back to global")

        self.calibration_ = ConformalCalibration(
            alpha=self.alpha, q_global=q_global, method=self.method,
            n_calibration=int(n), difficulty_bins=bins, q_by_bin=q_by_bin,
        )
        log.info("conformal calibrated: alpha=%.2f q_global=%.4f (x%.2f) n=%d",
                 self.alpha, q_global, float(np.exp(q_global)), n)
        return self

    # ------------------------------------------------------------------ #

    def _width(self, difficulty: np.ndarray | None, n: int) -> np.ndarray:
        c = self.calibration_
        assert c is not None, "call fit() first"
        if c.q_by_bin is None or difficulty is None:
            return np.full(n, c.q_global)
        edges = np.asarray(c.difficulty_bins, float)
        idx = np.clip(np.digitize(np.asarray(difficulty, float), edges[1:-1]),
                      0, len(c.q_by_bin) - 1)
        return np.asarray(c.q_by_bin, float)[idx]

    def interval(
        self, y_pred_log: np.ndarray, *, difficulty: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` price bounds for log-scale predictions."""
        p = np.asarray(y_pred_log, float)
        q = self._width(difficulty, len(p))
        lower = np.expm1(p - q)
        upper = np.expm1(p + q)
        return np.clip(lower, 0, None), upper

    def to_dict(self) -> dict:
        assert self.calibration_ is not None
        return self.calibration_.to_dict()

    @classmethod
    def from_dict(cls, d: dict) -> "SplitConformal":
        obj = cls(alpha=d["alpha"], method=d["method"])
        obj.calibration_ = ConformalCalibration(**d)
        return obj
