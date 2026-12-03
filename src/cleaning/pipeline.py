"""Phase 2A pipeline: raw files -> cleaned unified long-format dataset.

Run with::

    python -m src.cleaning.pipeline

Outputs
-------
data/interim/<source>_clean.parquet
    One file per source, all rows retained, fully flagged.
data/processed/unified_long.parquet
    All sources concatenated in the unified schema.
data/processed/primary_modeling.parquet
    The leakage-safe subset eligible for the primary exact-price model.
reports/results/phase2a_cleaning_report.json
    Machine-readable record of every count reported to the user.
"""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd

from src.cleaning import duplication, sources
from src.config import (
    CLEANING,
    INTERIM_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_logger,
    write_json,
)

log = get_logger(__name__)

LOADERS: dict[str, Callable[[], pd.DataFrame]] = {
    "med24": sources.load_med24,
    "mtm": sources.load_mtm,
    "bmtm": sources.load_bmtm,
    "vitros": sources.load_vitros,
}


def _bool(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].fillna(False).astype(bool)


def mark_primary_eligibility(
    df: pd.DataFrame, *, excluded_sources: set[str]
) -> pd.DataFrame:
    """Set ``usable_for_primary_model`` according to the Phase 2A rules.

    A row enters the primary exact-price modelling frame only when it:

    * has an available, non-suspicious price,
    * is an exact price rather than a "starting from" lower bound,
    * belongs to the ``standard`` price tier (Med24's regime) — resident and
      non-resident tiers are fundamentally different pricing regimes and are
      kept as supplementary data,
    * comes from a source not excluded for duplication.
    """
    eligible = (
        _bool(df, "price_available")
        & ~_bool(df, "price_is_suspicious")
        & ~_bool(df, "price_is_lower_bound")
        & df["price_tier"].eq("standard")
        & ~df["source"].isin(excluded_sources)
    )
    df["usable_for_primary_model"] = eligible
    return df


def validate(unified: pd.DataFrame, primary: pd.DataFrame) -> None:
    """Assert the invariants Phase 2A promises. Raises on any violation."""
    from src.config import PRICE_TIERS, UNAVAILABLE_REASONS, UNIFIED_COLUMNS

    assert list(unified.columns) == UNIFIED_COLUMNS, "unified schema drift"
    assert unified["record_id"].is_unique, "record_id must be unique"
    assert set(unified["price_tier"].dropna()) <= set(PRICE_TIERS), "unknown price tier"
    assert (
        set(unified["price_unavailable_reason"].dropna()) <= set(UNAVAILABLE_REASONS)
    ), "unknown unavailability reason"

    # An unavailable price must carry a reason, and vice versa.
    unavail = ~_bool(unified, "price_available")
    assert unified.loc[unavail, "price_unavailable_reason"].notna().all(), \
        "unavailable rows missing a reason"
    assert unified.loc[~unavail, "price_unavailable_reason"].isna().all(), \
        "available rows must not carry an unavailability reason"

    # No zero or negative price may ever be presented as available.
    assert not (unified.loc[_bool(unified, "price_available"), "price"] <= 0).any(), \
        "non-positive price marked available"

    # The primary frame must be free of every excluded condition.
    assert _bool(primary, "price_available").all()
    assert not _bool(primary, "price_is_suspicious").any()
    assert not _bool(primary, "price_is_lower_bound").any()
    assert (primary["price_tier"] == "standard").all()
    assert primary["price"].notna().all() and (primary["price"] > 0).all()
    assert "vitros" not in set(primary["source"]), "excluded source leaked into primary"

    log.info("validation passed: %d unified rows, %d primary rows",
             len(unified), len(primary))


def build() -> dict:
    """Execute the full Phase 2A cleaning pipeline and return the report dict."""
    ensure_dirs()
    report: dict = {"sources": {}}

    frames: dict[str, pd.DataFrame] = {}
    for name, loader in LOADERS.items():
        df = sources.flag_repeat_listings(sources.flag_junk_services(loader()))
        frames[name] = df
        df.to_parquet(INTERIM_DIR / f"{name}_clean.parquet", index=False)

        report["sources"][name] = {
            "rows_after_reshape": int(len(df)),
            "price_available": int(_bool(df, "price_available").sum()),
            "price_unavailable": int((~_bool(df, "price_available")).sum()),
            "unavailable_breakdown": df["price_unavailable_reason"]
            .value_counts(dropna=True).to_dict(),
            "suspicious": int(_bool(df, "price_is_suspicious").sum()),
            "suspicion_breakdown": df["suspicion_reason"]
            .value_counts(dropna=True).to_dict(),
            "review_flags": df["review_flag"].value_counts(dropna=True).to_dict(),
            "repeat_listings": int(_bool(df, "is_repeat_listing").sum()),
            "lower_bound": int(_bool(df, "price_is_lower_bound").sum()),
            "unique_services_normalized": int(df["service_normalized"].nunique()),
            "clinics": int(df["clinic"].nunique()),
            "regions": int(df["region"].nunique()),
            "price_tiers": df["price_tier"].value_counts().to_dict(),
        }

    # ---------------------- duplication analysis ---------------------- #
    med24 = frames["med24"]
    dup_evidence = []
    for src, tier in (("vitros", "standard"), ("bmtm", "resident"), ("mtm", "resident")):
        dup_evidence += [
            e.as_dict()
            for e in duplication.compare_source_to_med24(
                frames[src], med24, external_source=src, tier=tier
            )
        ]
    report["cross_source_duplication"] = dup_evidence
    report["med24_internal_duplication"] = duplication.internal_duplicate_report(med24)

    # Only Vitros is excluded, on confirmed price-identity evidence.
    excluded = {"vitros"}
    report["excluded_from_primary"] = sorted(excluded)

    # ---------------------- unified frames ---------------------- #
    unified = pd.concat(frames.values(), ignore_index=True)
    unified = mark_primary_eligibility(unified, excluded_sources=excluded)
    unified.to_parquet(PROCESSED_DIR / "unified_long.parquet", index=False)

    primary = unified[unified["usable_for_primary_model"]].reset_index(drop=True)
    primary.to_parquet(PROCESSED_DIR / "primary_modeling.parquet", index=False)

    supplementary = unified[~unified["usable_for_primary_model"]].reset_index(drop=True)
    supplementary.to_parquet(PROCESSED_DIR / "supplementary.parquet", index=False)

    report["unified"] = {
        "rows": int(len(unified)),
        "by_source": unified["source"].value_counts().to_dict(),
        "primary_rows": int(len(primary)),
        "supplementary_rows": int(len(supplementary)),
        "primary_by_source": primary["source"].value_counts().to_dict(),
        "primary_clinics": int(primary["clinic"].nunique()),
        "primary_regions": int(primary["region"].nunique()),
        "primary_categories": int(primary["category"].nunique()),
        "primary_unique_services": int(primary["service_normalized"].nunique()),
        "primary_price_stats": {
            k: float(v) for k, v in primary["price"].describe().items()
        },
    }

    validate(unified, primary)

    out = RESULTS_DIR / "phase2a_cleaning_report.json"
    write_json(out, report)
    log.info("wrote %s", out)
    return report


if __name__ == "__main__":  # pragma: no cover
    import pprint
    pprint.pprint(build(), width=120)
