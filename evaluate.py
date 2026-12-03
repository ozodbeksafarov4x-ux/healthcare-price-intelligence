#!/usr/bin/env python3
"""Evaluation entry point: reproduces every reported table and figure.

    python evaluate.py

Requires ``train.py`` to have been run first. Reads the saved artifacts, scores
the held-out test set, compares anomaly-detection methods, computes
interpretability, and writes:

    reports/results/evaluation_report.json
    reports/results/anomaly_comparison.csv
    reports/results/feature_importance.csv
    reports/results/interval_calibration.csv
    reports/figures/*.png

No number in the README or the application is typed by hand; everything comes
from this script's output.
"""

from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.anomaly.detect import (  # noqa: E402
    ResidualAnomalyDetector,
    isolation_forest_scores,
    service_iqr_flags,
)
from src.config import (  # noqa: E402
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_logger,
    read_json,
    write_json,
)
from src.evaluation.interpret import (  # noqa: E402
    linear_text_drivers,
    permutation_importance_grouped,
    shap_summary,
)
from src.evaluation.metrics import evaluate, evaluate_log, interval_metrics  # noqa: E402
from src.models.conformal import SplitConformal  # noqa: E402
from train import family_difficulty, three_way_service_split  # noqa: E402

log = get_logger("evaluate")

# A restrained, colour-blind-safe palette used across every figure.
INK = "#101828"
MUTED = "#667085"
ACCENT = "#3538cd"
ACCENT_2 = "#0e9384"
WARN = "#b54708"
GRID = "#e4e7ec"

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "600",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, color=INK, loc="left", pad=10)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_axisbelow(True)


def fig_price_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].hist(df["price"] / 1e6, bins=80, range=(0, 6),
                 color=ACCENT, alpha=.85, edgecolor="white", linewidth=.4)
    _style(axes[0], "Price distribution (0–6M UZS)", "million UZS", "listings")
    axes[1].hist(np.log10(df["price"].clip(lower=1)), bins=70,
                 color=ACCENT_2, alpha=.85, edgecolor="white", linewidth=.4)
    _style(axes[1], "Log₁₀ price — the scale the model is trained on",
           "log₁₀(price)", "listings")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "price_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_service_sparsity(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    levels = ["service_canonical_id", "service_family"]
    labels = ["canonical service", "service family"]
    width = 0.38
    buckets = ["1", "2–4", "5–9", "10–19", "20–49", "50+"]
    for i, (col, lab) in enumerate(zip(levels, labels)):
        vc = df[col].value_counts()
        counts = [
            (vc == 1).sum(), vc.between(2, 4).sum(), vc.between(5, 9).sum(),
            vc.between(10, 19).sum(), vc.between(20, 49).sum(), (vc >= 50).sum(),
        ]
        ax.bar(np.arange(len(buckets)) + i * width, counts, width,
               label=lab, color=[ACCENT, ACCENT_2][i], alpha=.88)
    ax.set_xticks(np.arange(len(buckets)) + width / 2)
    ax.set_xticklabels(buckets)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax, "Observation counts: services are sparse, families are not",
           "observations per identifier", "number of identifiers (log)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "service_sparsity.png", bbox_inches="tight")
    plt.close(fig)


def fig_actual_vs_predicted(y: np.ndarray, pred: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 4.6))
    ax.scatter(np.log10(np.clip(pred, 1, None)), np.log10(np.clip(y, 1, None)),
               s=4, alpha=.13, color=ACCENT, edgecolors="none")
    lims = [4, 8.2]
    ax.plot(lims, lims, color=INK, linewidth=1, linestyle="--", label="perfect")
    for k, ls in ((np.log10(2), ":"),):
        ax.plot(lims, [lims[0] + k, lims[1] + k], color=WARN, lw=.9, ls=ls)
        ax.plot(lims, [lims[0] - k, lims[1] - k], color=WARN, lw=.9, ls=ls,
                label="±2×")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Predicted vs actual (held-out test)",
           "log₁₀ predicted", "log₁₀ actual")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)


def fig_residuals(resid: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.hist(resid, bins=90, range=(-3, 3), color=ACCENT, alpha=.85,
            edgecolor="white", linewidth=.4)
    ax.axvline(0, color=INK, lw=1, ls="--")
    _style(ax, "Log-price residuals (actual − expected)",
           "log residual", "listings")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals.png", bbox_inches="tight")
    plt.close(fig)


def fig_model_comparison() -> None:
    path = RESULTS_DIR / "model_comparison.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "mae" not in df or df.empty:
        return
    order = ["random", "group_clinic", "group_service", "group_both"]
    df = df[df["split"].isin(order)]
    piv = df.pivot_table(index="model", columns="split", values="mae")
    piv = piv.reindex(columns=[c for c in order if c in piv.columns])
    piv = piv.sort_values(piv.columns[-1])
    fig, ax = plt.subplots(figsize=(8.6, max(3.2, 0.34 * len(piv))))
    piv.plot.barh(ax=ax, width=.78,
                  color=[ACCENT, ACCENT_2, "#7a5af8", WARN][:piv.shape[1]])
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, title="validation regime",
              title_fontsize=8)
    _style(ax, "Mean absolute error by model and validation regime",
           "MAE (UZS)", "")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_interval_calibration(cal: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(cal["nominal"] * 100, cal["empirical"], "o-", color=ACCENT, lw=1.6,
            ms=5, label="empirical")
    ax.plot([50, 99], [50, 99], "--", color=INK, lw=1, label="ideal")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax, "Conformal interval calibration",
           "nominal coverage (%)", "empirical coverage (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "interval_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_importance(imp: pd.DataFrame) -> None:
    if imp is None or imp.empty:
        return
    d = imp.sort_values("mae_increase")
    fig, ax = plt.subplots(figsize=(6.4, max(2.6, .42 * len(d))))
    ax.barh(d["block"], d["mae_increase"], color=ACCENT, alpha=.88, height=.62)
    _style(ax, "Permutation importance (held-out test)",
           "increase in MAE when block is shuffled (UZS)", "")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_regions(df: pd.DataFrame) -> None:
    g = (df.groupby("region")
         .agg(n=("price", "size"), median=("price", "median"))
         .sort_values("n", ascending=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].barh(g.index[::-1], g["n"][::-1], color=ACCENT, alpha=.88, height=.65)
    axes[0].set_xscale("log")
    _style(axes[0], "Listings per region (log scale)", "listings", "")
    axes[1].barh(g.index[::-1], g["median"][::-1] / 1000, color=ACCENT_2,
                 alpha=.88, height=.65)
    _style(axes[1], "Median price by region", "thousand UZS", "")
    for i, (r, row) in enumerate(g[::-1].iterrows()):
        axes[1].text(row["median"] / 1000, i, f"  n={int(row['n']):,}",
                     va="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regions.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    meta = read_json(MODELS_DIR / "metadata.json")
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    conf = SplitConformal.from_dict(read_json(MODELS_DIR / "conformal.json"))
    detector = ResidualAnomalyDetector.from_dict(
        read_json(MODELS_DIR / "anomaly.json"))

    df = pd.read_parquet(PROCESSED_DIR / "modeling_dataset.parquet")
    df = df[df["usable_for_primary_model"].fillna(False).astype(bool)].reset_index(
        drop=True)
    y = df["price"].to_numpy(float)

    tr, ca, te = three_way_service_split(df, seed=meta["seed"])
    Xte, yte = df.iloc[te], y[te]
    pred_log = model.predict_log(Xte)
    pred = np.expm1(pred_log)
    resid = np.log1p(yte) - pred_log

    log.info("scoring %d held-out listings", len(te))
    scale_metrics = evaluate(yte, pred)
    log_metrics = evaluate_log(yte, pred)

    # ---------------- interval calibration curve ---------------- #
    support = df.iloc[tr]["service_family"].value_counts()
    diff_ca = family_difficulty(df.iloc[ca], support)
    diff_te = family_difficulty(Xte, support)
    rows = []
    for alpha in (0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
        c = SplitConformal(alpha=alpha, method="normalized")
        c.fit(y[ca], model.predict_log(df.iloc[ca]), difficulty=diff_ca)
        lo, hi = c.interval(pred_log, difficulty=diff_te)
        m = interval_metrics(yte, lo, hi)
        rows.append({"nominal": 1 - alpha, "empirical": m["coverage"],
                     "median_width_ratio": m["median_width_ratio"]})
    cal = pd.DataFrame(rows)
    cal.to_csv(RESULTS_DIR / "interval_calibration.csv", index=False)

    # ---------------- anomaly method comparison ---------------- #
    z = detector.score(yte, pred_log)
    labels = detector.label(z)
    iqr_flags = service_iqr_flags(Xte)
    try:
        Z = model.transformer.transform(Xte)
        if isinstance(Z, pd.DataFrame):
            Zn = Z.copy()
            for c in Zn.columns:
                if str(Zn[c].dtype) == "category":
                    Zn[c] = Zn[c].cat.codes
            Zi = Zn.to_numpy(float)
        else:
            # Isolation Forest over 10^5 sparse columns is neither fast nor
            # meaningful; reduce to dense components first.
            from sklearn.decomposition import TruncatedSVD
            Zi = TruncatedSVD(n_components=40,
                              random_state=meta["seed"]).fit_transform(Z)
        iso = isolation_forest_scores(Zi)
        iso_flag = iso >= np.quantile(iso, 0.95)
    except Exception as exc:
        log.warning("isolation forest skipped: %s", exc)
        iso_flag = np.zeros(len(te), dtype=bool)

    resid_flag = np.abs(z) >= detector.config_.z_high
    defined = iqr_flags.notna().to_numpy()
    iqr_bool = iqr_flags.fillna(False).astype(bool).to_numpy()

    anomaly_cmp = pd.DataFrame([
        {"method": "residual_robust_z (primary)", "flag_rate_pct":
            float(resid_flag.mean() * 100), "defined_on_pct": 100.0,
         "agreement_with_primary_pct": 100.0,
         "note": "conditions on the service; detects unusual price given what it is"},
        {"method": "service_iqr", "flag_rate_pct":
            float(iqr_bool[defined].mean() * 100) if defined.any() else float("nan"),
         "defined_on_pct": float(defined.mean() * 100),
         "agreement_with_primary_pct":
            float((iqr_bool[defined] == resid_flag[defined]).mean() * 100)
            if defined.any() else float("nan"),
         "note": "model-free but undefined for sparse services"},
        {"method": "isolation_forest", "flag_rate_pct":
            float(iso_flag.mean() * 100), "defined_on_pct": 100.0,
         "agreement_with_primary_pct":
            float((iso_flag == resid_flag).mean() * 100),
         "note": "flags unusual feature combinations, not unusual prices"},
    ])
    anomaly_cmp.to_csv(RESULTS_DIR / "anomaly_comparison.csv", index=False)

    # ---------------- interpretability ---------------- #
    try:
        imp = permutation_importance_grouped(model, Xte, yte)
        imp.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    except Exception as exc:
        log.warning("permutation importance skipped: %s", exc)
        imp = pd.DataFrame()
    shap_tbl = shap_summary(model, Xte)
    if shap_tbl is not None:
        shap_tbl.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)

    drivers = linear_text_drivers(model)
    if drivers is not None:
        drivers.to_csv(RESULTS_DIR / "linear_price_drivers.csv", index=False)
        log.info("wrote linear_price_drivers.csv (%d rows)", len(drivers))

    # ---------------- figures ---------------- #
    fig_price_distribution(df)
    fig_service_sparsity(df)
    fig_actual_vs_predicted(yte, pred)
    fig_residuals(resid)
    fig_model_comparison()
    fig_interval_calibration(cal)
    fig_importance(imp)
    fig_regions(df)

    report = {
        "model": meta["model_name"],
        "test_rows": int(len(te)),
        "scale_metrics": scale_metrics,
        "log_metrics": log_metrics,
        "interval_calibration": cal.to_dict("records"),
        "anomaly_comparison": anomaly_cmp.to_dict("records"),
        "anomaly_label_distribution": pd.Series(labels).value_counts().to_dict(),
        "feature_importance": imp.to_dict("records") if len(imp) else [],
        "shap_importance": shap_tbl.to_dict("records") if shap_tbl is not None else [],
        "linear_price_drivers": drivers.to_dict("records") if drivers is not None else [],
        "figures": sorted(p.name for p in FIGURES_DIR.glob("*.png")),
    }
    write_json(RESULTS_DIR / "evaluation_report.json", report)

    log.info("MAE=%s medianAE=%s R2=%.3f logRMSE=%.3f",
             f"{scale_metrics['mae']:,.0f}", f"{scale_metrics['median_ae']:,.0f}",
             scale_metrics["r2"], log_metrics["log_rmse"])
    log.info("wrote evaluation_report.json and %d figures",
             len(report["figures"]))


if __name__ == "__main__":
    main()
