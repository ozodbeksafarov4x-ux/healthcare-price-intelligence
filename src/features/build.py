"""Leakage-safe feature construction.

Everything here is expressed as scikit-learn transformers assembled into a
``ColumnTransformer``, so that ``fit`` is only ever called on a training fold
and ``transform`` is applied to test data with frozen statistics. There is no
step that touches the target outside a fitted estimator, and no frequency or
aggregate is computed over the full dataset.

Two representations
-------------------
``sparse``
    TF-IDF over service text (word and character n-grams) concatenated with
    one-hot categoricals and numeric attributes. Suits regularised linear
    models, which handle 10^5-dimensional sparse text well.

``tabular``
    Categorical columns left as pandas ``category`` dtype plus numeric
    attributes and a truncated-SVD compression of the text block. Suits
    gradient-boosted trees, which cannot exploit raw high-dimensional sparse
    text but do well on dense semantic components.

Why character n-grams
---------------------
78% of services occur exactly once, so the model cannot rely on having seen a
service string before. Character n-grams let an unseen name such as
``МРТ пояснично-крестцового отдела с контрастом`` share evidence with every
other ``МРТ`` and every other ``с контрастом`` listing. This is the mechanism
that makes the unseen-service scenario tractable at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

from src.config import RANDOM_SEED, get_logger

log = get_logger(__name__)

TEXT_COL = "service_canonical"

CATEGORICAL_COLS = [
    "region",
    "clinic",
    "category",
    "group",
    "service_family",
]

#: Attribute columns produced by :func:`src.matching.normalize.extract_attributes`.
BOOL_ATTR_COLS = [
    "attr_contrast", "attr_anesthesia", "attr_child", "attr_repeat_visit",
    "attr_primary_visit", "attr_bilateral", "attr_unilateral", "attr_package",
    "attr_urgent", "attr_surgery", "attr_laparoscopic", "attr_consultation",
    "attr_quantitative", "attr_home_visit", "attr_has_parens", "attr_has_digits",
    "attr_is_latin",
]

NUM_ATTR_COLS = [
    "attr_category_num", "attr_duration_min", "attr_age_from", "attr_age_to",
    "attr_quantity", "attr_n_tokens", "attr_n_chars",
]


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode how often each category value occurred **in the training fold**.

    Frequency is a legitimate feature (a clinic with 2,000 listings is a
    different kind of provider from one with 12) and, unlike target encoding,
    it does not touch ``y`` at all. Unseen values at transform time get 0,
    which correctly signals "not present in training".
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "FrequencyEncoder":
        self.maps_ = {
            c: X[c].astype("string").value_counts().to_dict() for c in self.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(X), len(self.columns)), dtype=float)
        for j, c in enumerate(self.columns):
            out[:, j] = X[c].astype("string").map(self.maps_[c]).fillna(0).to_numpy()
        return np.log1p(out)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array([f"freq_{c}" for c in self.columns])


class NumericAttributes(BaseEstimator, TransformerMixin):
    """Pass numeric attributes through, with missingness kept as an explicit flag.

    ``NaN`` in these columns means "the service name does not state this
    attribute", which is informative. It is encoded as a companion indicator
    column rather than imputed away.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    @staticmethod
    def _as_float(series: pd.Series) -> pd.Series:
        """Coerce to float64.

        The ``astype`` is not redundant: these columns arrive from parquet as
        pandas nullable ``Int64``, and filling an ``Int64`` column with a
        fractional median raises ``Invalid value '8.5' for dtype 'Int64'``.
        """
        return pd.to_numeric(series, errors="coerce").astype("float64")

    def fit(self, X: pd.DataFrame, y=None) -> "NumericAttributes":
        self.medians_ = {c: float(self._as_float(X[c]).median())
                         for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        blocks = []
        for c in self.columns:
            v = self._as_float(X[c])
            missing = v.isna().to_numpy(dtype=float)
            med = self.medians_[c]
            filled = v.fillna(0.0 if np.isnan(med) else med).to_numpy(dtype=float)
            blocks.append(filled)
            blocks.append(missing)
        return np.column_stack(blocks)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = []
        for c in self.columns:
            names += [c, f"{c}__ismissing"]
        return np.array(names)


class BooleanAttributes(BaseEstimator, TransformerMixin):
    """Cast boolean attribute columns to float, tolerating object dtype."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "BooleanAttributes":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            X[c].fillna(False).astype(bool).to_numpy(dtype=float)
            for c in self.columns
        ])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.columns)


@dataclass
class FeatureConfig:
    """Declarative description of the feature space, persisted with the model."""

    text_col: str = TEXT_COL
    categorical_cols: list[str] = field(default_factory=lambda: list(CATEGORICAL_COLS))
    bool_attr_cols: list[str] = field(default_factory=lambda: list(BOOL_ATTR_COLS))
    num_attr_cols: list[str] = field(default_factory=lambda: list(NUM_ATTR_COLS))
    freq_cols: list[str] = field(
        default_factory=lambda: ["clinic", "service_family", "category", "region"])
    word_max_features: int = 60_000
    char_max_features: int = 120_000
    char_ngram: tuple[int, int] = (3, 5)
    word_ngram: tuple[int, int] = (1, 2)
    min_df: int = 2
    svd_components: int = 160
    use_clinic: bool = True
    random_state: int = RANDOM_SEED

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["char_ngram"] = list(d["char_ngram"])
        d["word_ngram"] = list(d["word_ngram"])
        return d

    def active_categoricals(self) -> list[str]:
        """Categoricals actually used, honouring ``use_clinic``.

        The clinic-blind variant exists for the clinic pricing profile: to
        measure how a clinic's prices compare with the market, the reference
        model must not already know which clinic it is looking at.
        """
        if self.use_clinic:
            return self.categorical_cols
        return [c for c in self.categorical_cols if c != "clinic"]


def _text_pipeline(cfg: FeatureConfig) -> Pipeline:
    """Word + character TF-IDF union over the service text column."""
    from sklearn.pipeline import FeatureUnion

    return Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=cfg.word_ngram,
                max_features=cfg.word_max_features, min_df=cfg.min_df,
                sublinear_tf=True, strip_accents=None, lowercase=True)),
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=cfg.char_ngram,
                max_features=cfg.char_max_features, min_df=cfg.min_df,
                sublinear_tf=True, lowercase=True)),
        ])),
    ])


def build_sparse_transformer(cfg: FeatureConfig) -> Pipeline:
    """Feature space for regularised linear models.

    A ``MaxAbsScaler`` is appended because the blocks live on incompatible
    scales: TF-IDF weights are in [0, 1] while ``attr_n_chars`` reaches ~200.
    Gradient-descent solvers diverge outright on that mix (an unscaled SGD
    elastic net produced a MAE of 1.9e8 UZS). ``MaxAbsScaler`` is the right
    choice here because it rescales without centering and therefore keeps the
    matrix sparse.
    """
    cats = cfg.active_categoricals()
    column_transformer = ColumnTransformer(
        transformers=[
            ("text", _text_pipeline(cfg), cfg.text_col),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), cats),
            ("bool", BooleanAttributes(cfg.bool_attr_cols), cfg.bool_attr_cols),
            ("num", NumericAttributes(cfg.num_attr_cols), cfg.num_attr_cols),
            ("freq", FrequencyEncoder(cfg.freq_cols), cfg.freq_cols),
        ],
        sparse_threshold=1.0,
        n_jobs=None,
    )
    return Pipeline([
        ("columns", column_transformer),
        ("scale", MaxAbsScaler()),
    ])


class TabularFeatures(BaseEstimator, TransformerMixin):
    """Dense feature frame for gradient-boosted trees.

    Text is compressed with truncated SVD into ``svd_components`` dense
    components. Categoricals are integer-coded with a vocabulary frozen at fit
    time; unseen values map to ``-1``, which LightGBM treats as its own level.
    """

    def __init__(self, cfg: FeatureConfig) -> None:
        self.cfg = cfg

    def fit(self, X: pd.DataFrame, y=None) -> "TabularFeatures":
        cfg = self.cfg
        self.cats_ = cfg.active_categoricals()
        self.text_ = _text_pipeline(cfg).fit(X[cfg.text_col].fillna(""))
        Z = self.text_.transform(X[cfg.text_col].fillna(""))
        n_comp = min(cfg.svd_components, min(Z.shape) - 1)
        self.svd_ = TruncatedSVD(n_components=max(n_comp, 2),
                                 random_state=cfg.random_state).fit(Z)
        self.vocab_ = {
            c: {v: i for i, v in enumerate(X[c].astype("string").fillna("__na__").unique())}
            for c in self.cats_
        }
        self.bools_ = BooleanAttributes(cfg.bool_attr_cols).fit(X)
        self.nums_ = NumericAttributes(cfg.num_attr_cols).fit(X)
        self.freq_ = FrequencyEncoder(cfg.freq_cols).fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        Z = self.svd_.transform(self.text_.transform(X[cfg.text_col].fillna("")))
        out = pd.DataFrame(
            Z, columns=[f"svd_{i}" for i in range(Z.shape[1])], index=X.index)
        for c in self.cats_:
            codes = X[c].astype("string").fillna("__na__").map(self.vocab_[c])
            out[c] = codes.fillna(-1).astype(int).astype("category")
        b = self.bools_.transform(X)
        for j, name in enumerate(self.bools_.get_feature_names_out()):
            out[name] = b[:, j]
        n = self.nums_.transform(X)
        for j, name in enumerate(self.nums_.get_feature_names_out()):
            out[name] = n[:, j]
        f = self.freq_.transform(X)
        for j, name in enumerate(self.freq_.get_feature_names_out()):
            out[name] = f[:, j]
        return out

    @property
    def categorical_feature_names(self) -> list[str]:
        return list(self.cats_)
