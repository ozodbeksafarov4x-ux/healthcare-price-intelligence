#!/usr/bin/env python3
"""Build a small, committable demo dataset so a public deployment can run.

    python make_demo_data.py [--rows 9000]

Why this exists
---------------
The full scrape is not redistributed (see "Data availability" in the README),
so ``data/processed/`` is gitignored. But a hosted demo needs *some* reference
data: without it the app cannot show market medians, comparable counts or
autocomplete.

The compromise is a sample committed under ``data/demo/`` and clearly labelled
as such in the interface.

Why the sample is uniform
-------------------------
The first version of this script stratified by ``family x price decile`` with a
floor of one row per stratum, so that rare families would survive. Measured
against the full data, that pushed the median price from 150,000 to 170,000 UZS
— a 13% upward bias, because rare services are disproportionately expensive
surgical procedures. The application *displays* median prices, so a sample that
misreports them is worse than no demo at all.

A uniform random sample is therefore used instead. It preserves the price
distribution in expectation, at the cost of dropping some rare services from
autocomplete — a visible, harmless degradation rather than an invisible,
misleading one. The fidelity table printed at the end quantifies exactly what
was kept.

The **model itself is unaffected** — it was trained on the full dataset and is
committed as a fitted artifact. Only the lookup table used for empirical market
statistics is reduced.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, PROJECT_ROOT, RANDOM_SEED, get_logger

log = get_logger("demo-data")

DEMO_DIR = PROJECT_ROOT / "data" / "demo"
DEMO_FILE = DEMO_DIR / "reference_sample.parquet"

REFERENCE_COLUMNS = [
    "service_canonical", "service_canonical_id", "service_family", "category",
    "group", "region", "clinic", "price", "service_raw",
]


def uniform_sample(
    df: pd.DataFrame, target_rows: int, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Uniform random sample. Unbiased for every statistic the app displays."""
    if target_rows >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=target_rows, random_state=seed).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=9000,
                    help="approximate number of rows to keep (default 9000)")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    source = PROCESSED_DIR / "modeling_dataset.parquet"
    if not source.exists():
        print(f"ERROR: {source} not found.\nRun the pipeline first:\n"
              "    python setup_data.py\n"
              "    python -m src.cleaning.pipeline\n"
              "    python -m src.matching.pipeline", file=sys.stderr)
        return 1

    df = pd.read_parquet(source)
    df = df[df["usable_for_primary_model"].fillna(False).astype(bool)]
    full = df[REFERENCE_COLUMNS].reset_index(drop=True)

    sample = uniform_sample(full, args.rows, seed=args.seed)

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(DEMO_FILE, index=False, compression="zstd")
    size_mb = DEMO_FILE.stat().st_size / 1e6

    # Report how faithfully the sample preserves the full distribution, so the
    # reduction is a measured decision rather than an assumed-harmless one.
    def stats(d: pd.DataFrame) -> dict:
        return {
            "rows": len(d),
            "clinics": d["clinic"].nunique(),
            "regions": d["region"].nunique(),
            "categories": d["category"].nunique(),
            "families": d["service_family"].nunique(),
            "services": d["service_canonical_id"].nunique(),
            "median_price": d["price"].median(),
            "p25": d["price"].quantile(0.25),
            "p75": d["price"].quantile(0.75),
        }

    a, b = stats(full), stats(sample)
    print(f"\nWrote {DEMO_FILE.relative_to(PROJECT_ROOT)}  ({size_mb:.2f} MB)\n")
    print(f"{'':18s} {'full':>12s} {'sample':>12s} {'kept':>8s}")
    for k in a:
        keep = f"{b[k] / a[k] * 100:6.1f}%" if a[k] else "     —"
        fmt = ",.0f" if a[k] > 1000 else ",.0f"
        print(f"{k:18s} {a[k]:>12{fmt}} {b[k]:>12{fmt}} {keep:>8s}")

    print("\nThis file is safe to commit. The full scrape stays local.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
