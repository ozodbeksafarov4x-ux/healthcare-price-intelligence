"""Phase 2C pipeline: normalization, attribute extraction, canonical ids.

Run with::

    python -m src.matching.pipeline

Reads ``data/processed/unified_long.parquet`` and writes
``data/processed/modeling_dataset.parquet`` plus
``reports/results/normalization_report.json``.
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_logger,
    write_json,
)
from src.matching.cluster import build_canonical_ids, cluster_examples
from src.matching.normalize import (
    assign_family_series,
    canonicalize_series,
    extract_attributes,
)

log = get_logger(__name__)


def service_structure_stats(series: pd.Series, label: str) -> dict:
    """Observation-count structure of a service-identifier column."""
    vc = series.value_counts()
    n = len(series)
    return {
        "label": label,
        "rows": int(n),
        "unique": int(len(vc)),
        "n_eq_1": int((vc == 1).sum()),
        "n_ge_2": int((vc >= 2).sum()),
        "n_ge_5": int((vc >= 5).sum()),
        "n_ge_10": int((vc >= 10).sum()),
        "n_ge_20": int((vc >= 20).sum()),
        "n_ge_50": int((vc >= 50).sum()),
        "n_ge_100": int((vc >= 100).sum()),
        "pct_singleton_services": round((vc == 1).sum() / len(vc) * 100, 2),
        "rows_in_repeated": int(vc[vc >= 2].sum()),
        "pct_rows_repeated": round(vc[vc >= 2].sum() / n * 100, 2),
        "rows_ge_10": int(vc[vc >= 10].sum()),
        "pct_rows_ge_10": round(vc[vc >= 10].sum() / n * 100, 2),
    }


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical text, family, attributes and canonical ids to a frame."""
    df = df.copy()
    df["service_canonical"] = canonicalize_series(df["service_normalized"])
    df["service_family"] = assign_family_series(df["service_canonical"], df["category"])
    df = pd.concat([df, extract_attributes(df["service_canonical"])], axis=1)
    ids = build_canonical_ids(df)
    df = pd.concat([df, ids], axis=1)
    return df


def build() -> dict:
    ensure_dirs()
    unified = pd.read_parquet(PROCESSED_DIR / "unified_long.parquet")
    enriched = enrich(unified)
    enriched.to_parquet(PROCESSED_DIR / "modeling_dataset.parquet", index=False)

    primary = enriched[enriched["usable_for_primary_model"].fillna(False).astype(bool)]

    report = {
        "vocabulary": {
            "distinct_service_normalized": int(unified["service_normalized"].nunique()),
            "distinct_service_canonical": int(enriched["service_canonical"].nunique()),
            "distinct_canonical_ids": int(enriched["service_canonical_id"].nunique()),
            "distinct_families": int(enriched["service_family"].nunique()),
        },
        "primary_structure": {
            "service_normalized": service_structure_stats(
                primary["service_normalized"], "service_normalized (before)"),
            "service_canonical": service_structure_stats(
                primary["service_canonical"], "service_canonical (after text rules)"),
            "service_canonical_id": service_structure_stats(
                primary["service_canonical_id"], "service_canonical_id (after fuzzy)"),
            "service_family": service_structure_stats(
                primary["service_family"], "service_family (hierarchical)"),
        },
        "match_confidence": primary["match_confidence"].value_counts().to_dict(),
        "attribute_prevalence": {
            c: int(primary[c].sum())
            for c in primary.columns
            if c.startswith("attr_") and primary[c].map(type).eq(bool).all()
        },
        "largest_clusters": cluster_examples(primary).to_dict("records"),
    }

    out = RESULTS_DIR / "normalization_report.json"
    write_json(out, report)
    log.info("wrote %s", out)
    return report


if __name__ == "__main__":  # pragma: no cover
    r = build()
    print(json.dumps(r["primary_structure"], ensure_ascii=False, indent=2))
    print(json.dumps(r["match_confidence"], ensure_ascii=False, indent=2))
