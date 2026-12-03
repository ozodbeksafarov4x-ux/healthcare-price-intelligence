"""Cross-source duplication detection.

The question this module answers is *"do two sources describe the same
provider?"*, which is not the same as *"do two sources list the same service
names?"*. Laboratory test names are near-universal, so name overlap alone is a
weak signal. The discriminating evidence is **price identity**: independent
providers do not price hundreds of services identically to the som.

Every candidate is reported with its evidence; nothing is removed here.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from src.config import get_logger

log = get_logger(__name__)


@dataclass
class DuplicateEvidence:
    """Evidence that an external source duplicates a Med24 clinic."""

    external_source: str
    med24_clinic: str
    med24_region: str
    external_services: int
    matched_services: int
    match_rate: float
    comparable_prices: int
    identical_prices: int
    price_agreement: float
    verdict: str

    def as_dict(self) -> dict:
        return asdict(self)


def compare_source_to_med24(
    external: pd.DataFrame,
    med24: pd.DataFrame,
    *,
    external_source: str,
    top_n: int = 5,
    tier: str = "resident",
) -> list[DuplicateEvidence]:
    """Rank Med24 clinics by how strongly they look like the same provider.

    Parameters
    ----------
    external:
        Cleaned external source in unified schema.
    med24:
        Cleaned Med24 frame in unified schema.
    external_source:
        Label used in the returned evidence.
    top_n:
        How many candidate clinics to report.
    tier:
        Which price tier of the external source to compare. Med24 publishes a
        single tier, and for MTM/BMTM the resident tier is the comparable one.

    Returns
    -------
    list[DuplicateEvidence]
        Ordered by matched service count, descending.
    """
    ext = external[external["price_tier"].isin([tier, "standard"])]
    ext = ext[ext["price_available"] & ~ext["price_is_suspicious"]]
    ext_prices = ext.groupby("service_normalized")["price"].median()
    ext_services = set(ext_prices.index.dropna())

    if not ext_services:
        return []

    med = med24[med24["price_available"] & ~med24["price_is_suspicious"]]
    hits = med[med["service_normalized"].isin(ext_services)]

    ranked = (
        hits.groupby(["clinic", "region"])["service_normalized"]
        .nunique()
        .sort_values(ascending=False)
        .head(top_n)
    )

    evidence: list[DuplicateEvidence] = []
    for (clinic, region), matched in ranked.items():
        clinic_prices = (
            med[med["clinic"] == clinic]
            .groupby("service_normalized")["price"]
            .median()
        )
        joined = pd.concat(
            [clinic_prices.rename("med24"), ext_prices.rename("external")],
            axis=1, join="inner",
        ).dropna()
        identical = int((joined["med24"] == joined["external"]).sum())
        agreement = identical / len(joined) if len(joined) else 0.0

        if agreement >= 0.95 and len(joined) >= 25:
            verdict = "same_provider_confirmed"
        elif agreement >= 0.60 and len(joined) >= 25:
            verdict = "same_provider_suspected"
        else:
            verdict = "distinct_provider_service_overlap_only"

        evidence.append(DuplicateEvidence(
            external_source=external_source,
            med24_clinic=str(clinic),
            med24_region=str(region),
            external_services=len(ext_services),
            matched_services=int(matched),
            match_rate=round(matched / len(ext_services), 4),
            comparable_prices=len(joined),
            identical_prices=identical,
            price_agreement=round(agreement, 4),
            verdict=verdict,
        ))

    return evidence


def internal_duplicate_report(med24: pd.DataFrame) -> dict:
    """Quantify repeated listings inside Med24.

    Near-duplicate listings are a leakage risk: the same clinic/service pair
    appearing in both a training and a test fold makes the task artificially
    easy. This report sizes the problem for Phase 2E.
    """
    priced = med24[med24["price_available"]]
    pair = priced.groupby(["clinic", "service_normalized"])
    n_pairs = pair.ngroups
    multi = pair["price"].nunique()

    return {
        "rows": int(len(med24)),
        "exact_full_row_duplicates": int(med24.duplicated().sum()),
        "duplicate_clinic_service_rows": int(
            med24.duplicated(["clinic", "service_normalized"]).sum()
        ),
        "clinic_service_pairs": int(n_pairs),
        "pairs_with_conflicting_prices": int((multi > 1).sum()),
        "duplicate_source_record_keys": int(med24["source_record_key"].duplicated().sum()),
    }
