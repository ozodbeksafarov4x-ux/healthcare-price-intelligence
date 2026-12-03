"""Model experiment runner: every model x every validation regime.

Run with::

    python -m src.models.experiments

Writes ``reports/results/model_comparison.csv`` and
``reports/results/experiments.json``.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_logger,
    write_json,
)
from src.evaluation.metrics import comparison_table, full_report
from src.evaluation.splits import assert_no_leakage, build_all_splits, leakage_audit
from src.features.build import FeatureConfig
from src.models.baselines import ALL_BASELINES
from src.models.zoo import MODEL_SPECS, RAW_TARGET_SPECS, fit_model

log = get_logger(__name__)


def load_primary() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "modeling_dataset.parquet")
    return df[df["usable_for_primary_model"].fillna(False).astype(bool)].reset_index(
        drop=True)


def run_baselines(df: pd.DataFrame, splits) -> list[dict]:
    y = df["price"].to_numpy(float)
    out = []
    for sp in splits:
        for B in ALL_BASELINES:
            m = B().fit(df.iloc[sp.train_idx], y[sp.train_idx])
            pred = m.predict(df.iloc[sp.test_idx])
            out.append(full_report(
                y[sp.test_idx], pred, model=m.name, family="baseline",
                scenario=sp.scenario, split=sp.name, target="price", seconds=0.0))
    return out


def run_models(df: pd.DataFrame, splits, specs, cfg: FeatureConfig) -> list[dict]:
    y = df["price"].to_numpy(float)
    out = []
    for sp in splits:
        Xtr, Xte = df.iloc[sp.train_idx], df.iloc[sp.test_idx]
        ytr, yte = y[sp.train_idx], y[sp.test_idx]
        for spec in specs:
            t0 = time.time()
            try:
                fm = fit_model(spec, cfg, Xtr, ytr)
                pred = fm.predict(Xte)
            except Exception as exc:  # pragma: no cover - surfaced in the report
                log.warning("%s failed on %s: %s", spec.name, sp.name, exc)
                out.append({"model": spec.name, "family": "ml", "scenario": sp.scenario,
                            "split": sp.name, "error": str(exc)})
                continue
            dt = time.time() - t0
            out.append(full_report(
                yte, pred, model=spec.name, family="ml", scenario=sp.scenario,
                split=sp.name, target="log1p" if spec.log_target else "price",
                seconds=round(dt, 1)))
            log.info("%-20s %-14s MAE=%s  logRMSE=%.3f  (%.0fs)",
                     spec.name, sp.name, f'{out[-1]["mae"]:>12,.0f}',
                     out[-1]["log_rmse"], dt)
    return out


def build() -> pd.DataFrame:
    ensure_dirs()
    df = load_primary()
    log.info("primary modelling frame: %d rows", len(df))

    splits = build_all_splits(df)
    for sp in splits:
        assert_no_leakage(df, sp)
    audits = [leakage_audit(df, sp) for sp in splits]

    cfg = FeatureConfig()
    records = run_baselines(df, splits)
    records += run_models(df, splits, MODEL_SPECS, cfg)
    records += run_models(df, splits, RAW_TARGET_SPECS, cfg)

    table = comparison_table(records)
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    write_json(RESULTS_DIR / "experiments.json",
               {"leakage_audit": audits, "feature_config": cfg.to_dict(),
                "records": records})
    log.info("wrote model_comparison.csv (%d rows)", len(table))
    return table


if __name__ == "__main__":  # pragma: no cover
    t = build()
    pd.set_option("display.width", 300)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print(t[["model", "split", "mae", "median_ae", "rmse", "r2",
             "log_rmse", "within_1.5x", "n"]].to_string(index=False))
