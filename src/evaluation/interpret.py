"""Model interpretability: permutation importance and SHAP.

Two complementary views:

**Permutation importance** is model-agnostic and measures what the model
*actually relies on* — shuffling a feature and watching the loss move. It is
computed on held-out data, because permutation importance on training data
measures memorisation rather than reliance.

**SHAP** decomposes an individual prediction into additive per-feature
contributions, which is what the application needs in order to explain a single
estimate to a user rather than describe the model in aggregate.

Grouped importance
------------------
Raw per-feature importance over ~160 SVD components is unreadable and
misleading: no single component means anything. Features are therefore
aggregated into interpretable blocks (service text, clinic, region, category,
family, medical attributes, frequency) and reported at that level, which is the
level at which the numbers can actually be reasoned about.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, get_logger

log = get_logger(__name__)

#: Maps a raw feature name onto an interpretable block. Patterns cover both the
#: tabular representation (``svd_*``, bare categorical names) and the sparse
#: ColumnTransformer representation (``text__*``, ``cat__clinic_*``, ...).
_BLOCK_PATTERNS: list[tuple[str, str]] = [
    (r"^svd_\d+$", "service text (SVD)"),
    (r"^(columns__)?text__", "service text (TF-IDF)"),
    (r"^(columns__)?cat__clinic", "clinic"),
    (r"^(columns__)?cat__region", "region"),
    (r"^(columns__)?cat__category", "category"),
    (r"^(columns__)?cat__group", "group"),
    (r"^(columns__)?cat__service_family", "service family"),
    (r"^(columns__)?(bool|num)__attr_n_(tokens|chars)", "text shape"),
    (r"^(columns__)?(bool|num)__attr_", "medical attributes"),
    (r"^(columns__)?freq__", "frequency encodings"),
    (r"^clinic$", "clinic"),
    (r"^region$", "region"),
    (r"^category$", "category"),
    (r"^group$", "group"),
    (r"^service_family$", "service family"),
    (r"^freq_", "frequency encodings"),
    (r"^attr_n_(tokens|chars)", "text shape"),
    (r"^attr_", "medical attributes"),
]


def feature_block(name: str) -> str:
    """Assign a raw feature name to an interpretable block.

    Examples
    --------
    >>> feature_block("svd_17")
    'service text (SVD)'
    >>> feature_block("attr_contrast")
    'medical attributes'
    >>> feature_block("freq_clinic")
    'frequency encodings'
    """
    for pattern, block in _BLOCK_PATTERNS:
        if re.search(pattern, name):
            return block
    return "other"


def permutation_importance_grouped(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_repeats: int = 3,
    seed: int = RANDOM_SEED,
    max_rows: int = 5000,
) -> pd.DataFrame:
    """Block-level permutation importance on held-out data.

    Whole blocks are permuted together. Permuting the 160 SVD components one at
    a time would understate the text block enormously, because the components
    are mutually redundant and the model simply routes around any single one.

    Returns
    -------
    pd.DataFrame
        ``block``, ``mae_increase`` (UZS) and ``pct_increase``, sorted by impact.
    """
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        idx = rng.choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), np.asarray(y)[idx]

    Z = model.transformer.transform(X)
    y = np.asarray(y, float)

    if isinstance(Z, pd.DataFrame):
        names = list(Z.columns)
        is_sparse = False
    else:
        names = _feature_names(model.transformer, Z.shape[1])
        Z = Z.tocsc()
        is_sparse = True

    def mae_of(matrix) -> float:
        pred = np.asarray(model.estimator.predict(matrix), dtype=float)
        return float(np.mean(np.abs(y - pred)))

    base = mae_of(Z)

    blocks: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        blocks.setdefault(feature_block(name), []).append(j)

    rows = []
    for block, cols in blocks.items():
        deltas = []
        for _ in range(n_repeats):
            order = rng.permutation(Z.shape[0])
            if is_sparse:
                perm = _permute_sparse_columns(Z, cols, order)
            else:
                perm = Z.copy()
                for c in cols:
                    perm[names[c]] = perm[names[c]].to_numpy()[order]
            deltas.append(mae_of(perm) - base)
        rows.append({
            "block": block,
            "n_features": len(cols),
            "mae_increase": float(np.mean(deltas)),
            "mae_increase_std": float(np.std(deltas)),
            "pct_increase": float(np.mean(deltas) / base * 100),
        })

    out = pd.DataFrame(rows).sort_values("mae_increase", ascending=False)
    out.insert(0, "baseline_mae", base)
    return out.reset_index(drop=True)


def _permute_sparse_columns(Z, cols: list[int], order: np.ndarray):
    """Row-shuffle a subset of columns of a sparse matrix, preserving layout.

    Implemented with sparse slicing plus a single column reordering rather than
    element assignment: converting a 5,000 x 180,000 matrix to LIL in order to
    assign into it costs minutes and gigabytes, whereas this runs in
    milliseconds.
    """
    from scipy import sparse as sp

    mask = np.zeros(Z.shape[1], dtype=bool)
    mask[cols] = True
    keep_idx = np.where(~mask)[0]
    perm_idx = np.where(mask)[0]

    stacked = sp.hstack([Z[:, keep_idx], Z[order][:, perm_idx]], format="csc")
    inverse = np.argsort(np.concatenate([keep_idx, perm_idx]))
    return stacked[:, inverse].tocsr()


def _feature_names(transformer, n_cols: int) -> list[str]:
    """Best-effort feature names for a fitted sparse pipeline."""
    for obj in (transformer, getattr(transformer, "named_steps", {}).get("columns")):
        if obj is None:
            continue
        try:
            names = list(obj.get_feature_names_out())
            if len(names) == n_cols:
                return names
        except Exception:
            continue
    return [f"f_{i}" for i in range(n_cols)]


def linear_text_drivers(
    model, *, top_k: int = 20
) -> pd.DataFrame | None:
    """Largest positive and negative coefficients of a linear model.

    A regularised linear model on TF-IDF has an interpretability advantage that
    tree ensembles do not: its coefficients are directly readable as
    multiplicative price effects. A coefficient of ``+0.25`` on a token means
    that, holding everything else fixed, listings containing it are priced about
    ``exp(0.25) = 1.28x`` higher.

    Returns ``None`` for non-linear estimators.
    """
    est = getattr(model.estimator, "estimator", model.estimator)
    coef = getattr(est, "coef_", None)
    if coef is None:
        return None
    coef = np.asarray(coef).ravel()
    names = _feature_names(model.transformer, len(coef))

    df = pd.DataFrame({"feature": names, "coefficient": coef})
    df["block"] = df["feature"].map(feature_block)
    df["multiplier"] = np.exp(df["coefficient"])
    # Strip the ColumnTransformer prefixes for readability.
    df["feature"] = df["feature"].str.replace(
        r"^(columns__)?(text__(word|char)__|cat__|bool__|num__|freq__)", "",
        regex=True)

    top = pd.concat([
        df.nlargest(top_k, "coefficient").assign(direction="increases price"),
        df.nsmallest(top_k, "coefficient").assign(direction="decreases price"),
    ])
    return top.reset_index(drop=True)


def shap_summary(
    model, X: pd.DataFrame, *, max_rows: int = 1500, seed: int = RANDOM_SEED
) -> pd.DataFrame | None:
    """Mean absolute SHAP value per interpretable block.

    Returns ``None`` when the estimator is not tree-based, since ``TreeExplainer``
    is the only variant fast enough to be worth running here and KernelExplainer
    on 10^5 sparse features is not practical.
    """
    try:
        import shap
    except ImportError:  # pragma: no cover
        log.warning("shap not installed; skipping")
        return None

    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        X = X.iloc[rng.choice(len(X), max_rows, replace=False)]
    Z = model.transformer.transform(X)
    if not isinstance(Z, pd.DataFrame):
        return None

    est = model.estimator
    booster = getattr(est, "estimator", est)          # unwrap LogTargetRegressor
    booster = getattr(booster, "model", booster)      # unwrap CatBoost adapter
    try:
        explainer = shap.TreeExplainer(booster)
        Znum = Z.copy()
        for c in Znum.columns:
            if str(Znum[c].dtype) == "category":
                Znum[c] = Znum[c].cat.codes
        values = explainer.shap_values(Znum, check_additivity=False)
    except Exception as exc:
        log.warning("SHAP failed (%s); skipping", exc)
        return None

    mean_abs = np.abs(np.asarray(values)).mean(axis=0)
    df = pd.DataFrame({"feature": Z.columns, "mean_abs_shap": mean_abs})
    df["block"] = df["feature"].map(feature_block)
    grouped = (df.groupby("block")["mean_abs_shap"].sum()
               .sort_values(ascending=False).reset_index())
    grouped["pct_of_total"] = (
        grouped["mean_abs_shap"] / grouped["mean_abs_shap"].sum() * 100)
    return grouped


def explain_prediction(
    model, row: pd.DataFrame, *, top_k: int = 6
) -> pd.DataFrame | None:
    """Per-feature SHAP contributions for a single prediction, on the log scale.

    Values are in log-price units; a contribution of ``+0.18`` multiplies the
    estimate by roughly ``exp(0.18) = 1.20``.
    """
    try:
        import shap
    except ImportError:  # pragma: no cover
        return None
    Z = model.transformer.transform(row)
    if not isinstance(Z, pd.DataFrame):
        return None
    booster = getattr(model.estimator, "estimator", model.estimator)
    booster = getattr(booster, "model", booster)
    try:
        Znum = Z.copy()
        for c in Znum.columns:
            if str(Znum[c].dtype) == "category":
                Znum[c] = Znum[c].cat.codes
        vals = shap.TreeExplainer(booster).shap_values(Znum, check_additivity=False)
    except Exception:
        return None
    contrib = pd.DataFrame({
        "feature": Z.columns,
        "contribution_log": np.asarray(vals)[0],
    })
    contrib["block"] = contrib["feature"].map(feature_block)
    grouped = contrib.groupby("block")["contribution_log"].sum().reset_index()
    grouped["multiplier"] = np.exp(grouped["contribution_log"])
    grouped["direction"] = np.where(
        grouped["contribution_log"] >= 0, "increases", "decreases")
    return grouped.reindex(
        grouped["contribution_log"].abs().sort_values(ascending=False).index
    ).head(top_k).reset_index(drop=True)
