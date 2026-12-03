#!/usr/bin/env python3
"""Final training entry point.

    python train.py [--model lightgbm] [--alpha 0.2]

Produces every artifact the application needs, so that the Streamlit app, the
API and the Telegram bot all load a pre-trained model instead of fitting one at
startup.

Split design
------------
A three-way split **grouped by canonical service**:

    TRAIN 60%   fits the model
    CALIB 20%   calibrates conformal intervals and anomaly thresholds
    TEST  20%   reports final performance, touched exactly once

Grouping by service means no service string appears in more than one of the
three parts. That matters for the calibration set specifically: split-conformal
coverage guarantees require the calibration residuals to be exchangeable with
the residuals seen in deployment, and a calibration set full of services the
model had already memorised would produce residuals that are far too small and
intervals that are far too narrow.

The interval difficulty score uses **family** support rather than service
support, because a genuinely new service has zero service-level support by
definition; its family is what carries the evidence.

Two models are fitted:

* the production model, using every feature including ``clinic``;
* a **clinic-blind** twin, identical but for the removal of ``clinic``, used to
  compute service-mix-adjusted clinic pricing profiles. Measuring how a clinic
  prices against the market requires a reference that does not already know
  which clinic it is looking at.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.anomaly.detect import ResidualAnomalyDetector, service_iqr_flags
from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    ensure_dirs,
    get_logger,
    write_json,
)
from src.evaluation.metrics import evaluate, evaluate_log, interval_metrics
from src.features.build import FeatureConfig
from src.models.clinic_profile import clinic_profiles, compute_residuals, region_profiles
from src.models.conformal import SplitConformal
from src.models.zoo import MODEL_SPECS, fit_model

log = get_logger("train")

TRAIN_FRAC, CALIB_FRAC = 0.60, 0.20


def three_way_service_split(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disjoint train/calibration/test indices, grouped by canonical service."""
    rng = np.random.default_rng(seed)
    groups = df["service_canonical_id"].astype("string").fillna("__na__").to_numpy()
    uniq = pd.unique(groups)
    rng.shuffle(uniq)

    sizes = pd.Series(groups).value_counts()
    target_tr, target_ca = len(df) * TRAIN_FRAC, len(df) * (TRAIN_FRAC + CALIB_FRAC)

    assign, total = {}, 0
    for g in uniq:
        bucket = 0 if total < target_tr else (1 if total < target_ca else 2)
        assign[g] = bucket
        total += sizes[g]

    b = np.array([assign[g] for g in groups])
    return np.where(b == 0)[0], np.where(b == 1)[0], np.where(b == 2)[0]


def family_difficulty(
    df: pd.DataFrame, support: pd.Series
) -> np.ndarray:
    """Local-difficulty score from training-fold family support.

    Large score = few comparable observations = wider interval.
    """
    n = df["service_family"].map(support).fillna(0.0).to_numpy(float)
    return 1.0 / np.log1p(1.0 + n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="ridge_text_strong",
                    help="model spec name from src.models.zoo.MODEL_SPECS")
    ap.add_argument("--alpha", type=float, default=0.2,
                    help="conformal miscoverage level (0.2 => 80%% intervals)")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    ensure_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DIR / "modeling_dataset.parquet")
    df = df[df["usable_for_primary_model"].fillna(False).astype(bool)].reset_index(
        drop=True)
    y = df["price"].to_numpy(float)
    log.info("primary frame: %d rows, %d clinics, %d services",
             len(df), df["clinic"].nunique(), df["service_canonical_id"].nunique())

    tr, ca, te = three_way_service_split(df, seed=args.seed)
    log.info("split: train=%d calib=%d test=%d", len(tr), len(ca), len(te))
    assert not (set(df.iloc[tr]["service_canonical_id"])
                & set(df.iloc[te]["service_canonical_id"])), "train/test service leak"
    assert not (set(df.iloc[tr]["service_canonical_id"])
                & set(df.iloc[ca]["service_canonical_id"])), "train/calib service leak"

    spec = next(s for s in MODEL_SPECS if s.name == args.model)
    cfg = FeatureConfig()

    # ---------------- production model ---------------- #
    log.info("fitting production model: %s", spec.name)
    model = fit_model(spec, cfg, df.iloc[tr], y[tr])

    pred_ca_log = model.predict_log(df.iloc[ca])
    pred_te_log = model.predict_log(df.iloc[te])
    pred_te = np.expm1(pred_te_log)

    # ---------------- conformal calibration ---------------- #
    support = df.iloc[tr]["service_family"].value_counts()
    conf = SplitConformal(alpha=args.alpha, method="normalized")
    conf.fit(y[ca], pred_ca_log, difficulty=family_difficulty(df.iloc[ca], support))
    lo, hi = conf.interval(pred_te_log,
                           difficulty=family_difficulty(df.iloc[te], support))

    # ---------------- anomaly calibration ---------------- #
    detector = ResidualAnomalyDetector().fit(y[ca], pred_ca_log)
    z_test = detector.score(y[te], pred_te_log)

    # ---------------- clinic-blind twin ---------------- #
    log.info("fitting clinic-blind reference model for pricing profiles")
    cfg_blind = FeatureConfig(use_clinic=False)
    blind = fit_model(spec, cfg_blind, df.iloc[tr], y[tr])
    blind_log_all = blind.predict_log(df)
    residuals_all = compute_residuals(y, blind_log_all)

    profiles = clinic_profiles(df, residuals_all)
    regions = region_profiles(df, residuals_all)
    profiles.to_csv(RESULTS_DIR / "clinic_profiles.csv", index=False)
    regions.to_csv(RESULTS_DIR / "region_profiles.csv", index=False)

    # ---------------- reference data for serving ---------------- #
    ref_cols = [
        "service_canonical", "service_canonical_id", "service_family", "category",
        "group", "region", "clinic", "price", "service_raw",
    ]
    df[ref_cols].to_parquet(PROCESSED_DIR / "reference_data.parquet", index=False)

    # ---------------- persist ---------------- #
    joblib.dump(model, MODELS_DIR / "final_model.joblib", compress=3)
    joblib.dump(blind, MODELS_DIR / "clinic_blind_model.joblib", compress=3)
    write_json(MODELS_DIR / "conformal.json", conf.to_dict())
    write_json(MODELS_DIR / "anomaly.json", detector.to_dict())
    write_json(MODELS_DIR / "feature_config.json", cfg.to_dict())

    test_metrics = evaluate(y[te], pred_te)
    test_log_metrics = evaluate_log(y[te], pred_te)
    cov = interval_metrics(y[te], lo, hi)

    metadata = {
        "model_name": spec.name,
        "model_notes": spec.notes,
        "target": "log1p(price)" if spec.log_target else "price",
        "seed": args.seed,
        "rows_total": int(len(df)),
        "rows_train": int(len(tr)),
        "rows_calibration": int(len(ca)),
        "rows_test": int(len(te)),
        "split": "three-way grouped by service_canonical_id",
        "clinics": int(df["clinic"].nunique()),
        "regions": int(df["region"].nunique()),
        "categories": int(df["category"].nunique()),
        "services": int(df["service_canonical_id"].nunique()),
        "families": int(df["service_family"].nunique()),
        "test_metrics": test_metrics,
        "test_log_metrics": test_log_metrics,
        "interval": {"alpha": args.alpha, "nominal_coverage": 1 - args.alpha, **cov},
        "anomaly": detector.to_dict(),
        "conformal": conf.to_dict(),
        # Reported against the *calibrated* thresholds, not the nominal
        # 2/3/4 sigma values, so the figures match what the app actually shows.
        "anomaly_test_label_rates": {
            label: float(rate * 100) for label, rate in
            pd.Series(detector.label(z_test)).value_counts(normalize=True).items()
        },
    }
    write_json(MODELS_DIR / "metadata.json", metadata)

    log.info("TEST  MAE=%s  medianAE=%s  R2=%.3f  logRMSE=%.3f",
             f"{test_metrics['mae']:,.0f}", f"{test_metrics['median_ae']:,.0f}",
             test_metrics["r2"], test_log_metrics["log_rmse"])
    log.info("INTERVAL nominal=%.0f%% empirical=%.1f%% median width ratio=%.2fx",
             (1 - args.alpha) * 100, cov["coverage"], cov["median_width_ratio"])
    log.info("artifacts written to %s", MODELS_DIR)


if __name__ == "__main__":
    main()
