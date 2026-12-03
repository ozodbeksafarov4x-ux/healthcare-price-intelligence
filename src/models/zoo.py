"""Candidate model definitions and the target-transform wrapper.

Each entry pairs a feature representation with an estimator. Models were chosen
for reasons specific to this dataset rather than popularity:

``ridge_text`` / ``elasticnet_text``
    Regularised linear models on the sparse TF-IDF space. With 10^5 text
    features and 78% singleton services, a linear model over character n-grams
    is the natural high-capacity-but-regularised choice, and it is the only
    family that can use the raw sparse text directly.

``lightgbm``
    Gradient boosting over SVD-compressed text plus native categoricals.
    Captures the interactions a linear model cannot (clinic x modality, for
    instance) at a fraction of CatBoost's training cost.

``catboost``
    Ordered target statistics for high-cardinality categoricals is exactly the
    problem posed by 319 clinics and 10k families, and CatBoost's ordered
    boosting is specifically designed to avoid the target leakage that naive
    target encoding introduces.

``random_forest``
    Included as a non-boosted tree reference so that the comparison is not
    purely between boosted variants.

Random forests and boosting on *raw* one-hot text were deliberately not tried:
at 10^5 sparse columns they are computationally wasteful and known to
underperform linear models on this kind of representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED
from src.features.build import FeatureConfig, TabularFeatures, build_sparse_transformer


# --------------------------------------------------------------------------- #
# Target transform
# --------------------------------------------------------------------------- #


class LogTargetRegressor:
    """Fit an estimator on ``log1p(y)`` and invert on prediction.

    The inverse is ``expm1``, which returns the conditional *median* of the
    price rather than its mean when the log residuals are symmetric. For a
    right-skewed target that is the honest point estimate to show a user: the
    conditional mean would sit above most observed prices. Smearing corrections
    that convert this back to a mean estimate are deliberately not applied, and
    the choice is documented rather than hidden.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator.fit(X, np.log1p(np.asarray(y, dtype=float)))
        return self

    #: log1p(price) can never legitimately exceed this (exp(21) ~ 1.3e9 UZS).
    LOG_CLIP = 21.0

    def predict(self, X) -> np.ndarray:
        return np.expm1(np.clip(self.predict_log(X), 0.0, self.LOG_CLIP))

    def predict_log(self, X) -> np.ndarray:
        raw = np.asarray(self.estimator.predict(X), dtype=float)
        return np.clip(np.nan_to_num(raw, nan=0.0), 0.0, self.LOG_CLIP)


@dataclass
class ModelSpec:
    """A named, reproducible (features, estimator, target) combination."""

    name: str
    representation: str          # "sparse" | "tabular"
    build: Callable[[FeatureConfig], Any]
    log_target: bool = True
    notes: str = ""


# --------------------------------------------------------------------------- #
# Estimator factories
# --------------------------------------------------------------------------- #


def _ridge(_: FeatureConfig):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=1.0, solver="sparse_cg", random_state=RANDOM_SEED)


def _ridge_strong(_: FeatureConfig):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=6.0, solver="sparse_cg", random_state=RANDOM_SEED)


def _elasticnet(_: FeatureConfig):
    from sklearn.linear_model import SGDRegressor
    # Full ElasticNet on a 180k-column sparse matrix is impractical; SGD with an
    # elastic-net penalty is the standard scalable equivalent.
    return SGDRegressor(
        loss="squared_error", penalty="elasticnet", l1_ratio=0.15,
        alpha=1e-4, max_iter=60, tol=1e-4, learning_rate="adaptive",
        eta0=0.01, random_state=RANDOM_SEED,
    )


def _lightgbm(_: FeatureConfig):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(
        n_estimators=700, learning_rate=0.06, num_leaves=96,
        min_child_samples=20, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, max_cat_to_onehot=4,
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )


def _lightgbm_fast(_: FeatureConfig):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(
        n_estimators=400, learning_rate=0.08, num_leaves=64,
        min_child_samples=25, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )


def _catboost(_: FeatureConfig):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=500, learning_rate=0.08, depth=6, l2_leaf_reg=3.0,
        loss_function="RMSE", random_seed=RANDOM_SEED, verbose=0,
        allow_writing_files=False,
    )


def _random_forest(_: FeatureConfig):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(
        n_estimators=120, min_samples_leaf=5, max_features=0.3,
        max_depth=24, n_jobs=-1, random_state=RANDOM_SEED,
    )


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec("ridge_text", "sparse", _ridge, True,
              "Ridge on word+char TF-IDF and one-hot categoricals"),
    ModelSpec("ridge_text_strong", "sparse", _ridge_strong, True,
              "Ridge with heavier regularisation, for unseen-group robustness"),
    ModelSpec("elasticnet_text", "sparse", _elasticnet, True,
              "SGD elastic net on the same sparse space"),
    ModelSpec("lightgbm", "tabular", _lightgbm, True,
              "LightGBM on SVD text + native categoricals"),
    ModelSpec("catboost", "tabular", _catboost, True,
              "CatBoost with ordered target statistics"),
    ModelSpec("random_forest", "tabular", _random_forest, True,
              "Random forest reference"),
]

#: Same feature space and estimator, raw target, for the transform study.
RAW_TARGET_SPECS: list[ModelSpec] = [
    ModelSpec("ridge_text__raw", "sparse", _ridge, False, "raw-price target"),
    ModelSpec("lightgbm__raw", "tabular", _lightgbm_fast, False, "raw-price target"),
]


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


class FittedModel:
    """A fitted (transformer, estimator) pair with a uniform predict API."""

    def __init__(self, spec: ModelSpec, transformer: Any, estimator: Any) -> None:
        self.spec = spec
        self.transformer = transformer
        self.estimator = estimator

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(self.transformer.transform(X)))

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        """Prediction on the log1p scale, used by the conformal layer."""
        Z = self.transformer.transform(X)
        if hasattr(self.estimator, "predict_log"):
            return self.estimator.predict_log(Z)
        return np.log1p(np.clip(np.asarray(self.estimator.predict(Z)), 0, None))


def fit_model(
    spec: ModelSpec, cfg: FeatureConfig, X: pd.DataFrame, y: np.ndarray
) -> FittedModel:
    """Fit a model spec on a training fold. Transformer is fitted here only."""
    if spec.representation == "sparse":
        transformer = build_sparse_transformer(cfg)
    else:
        transformer = TabularFeatures(cfg)

    Z = transformer.fit_transform(X, y)
    est = spec.build(cfg)

    if spec.name == "catboost":
        from catboost import Pool
        cats = [c for c in transformer.categorical_feature_names]
        Zc = Z.copy()
        for c in cats:
            Zc[c] = Zc[c].astype(str)
        target = np.log1p(y) if spec.log_target else y
        est.fit(Pool(Zc, target, cat_features=cats))
        wrapped = _CatBoostAdapter(est, cats, spec.log_target)
        return FittedModel(spec, transformer, wrapped)

    estimator = LogTargetRegressor(est) if spec.log_target else est
    estimator.fit(Z, y)
    return FittedModel(spec, transformer, estimator)


class _CatBoostAdapter:
    """Adapts CatBoost's string-categorical Pool interface to the common API."""

    def __init__(self, model, cat_cols: list[str], log_target: bool) -> None:
        self.model = model
        self.cat_cols = cat_cols
        self.log_target = log_target

    def _prep(self, Z: pd.DataFrame) -> pd.DataFrame:
        Zc = Z.copy()
        for c in self.cat_cols:
            Zc[c] = Zc[c].astype(str)
        return Zc

    def predict(self, Z: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict(self._prep(Z))
        return np.expm1(raw) if self.log_target else raw

    def predict_log(self, Z: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict(self._prep(Z))
        return raw if self.log_target else np.log1p(np.clip(raw, 0, None))
