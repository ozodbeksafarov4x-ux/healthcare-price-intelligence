"""Per-source loaders that map each raw file onto the unified long schema.

Each function takes the raw file, applies only source-specific structural
corrections, and returns a frame with the columns listed in
``src.config.UNIFIED_COLUMNS``. No row is dropped here; exclusion decisions are
expressed through the ``usable_for_primary_model`` flag so that the reasoning
stays inspectable.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.cleaning.prices import classify_price_frame, parse_price
from src.cleaning.text import is_junk_service, normalize_series
from src.config import CLEANING, RAW_FILES, UNIFIED_COLUMNS, get_logger

log = get_logger(__name__)


def _record_id(source: str, keys: pd.DataFrame) -> pd.Series:
    """Deterministic row identifier derived from source + natural key."""
    joined = keys.astype(str).agg("|".join, axis=1)
    return joined.map(
        lambda s: f"{source}_" + hashlib.sha1(f"{source}|{s}".encode()).hexdigest()[:16]
    )


def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing unified columns and order them consistently."""
    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[UNIFIED_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Med24
# --------------------------------------------------------------------------- #


def load_med24() -> pd.DataFrame:
    """Load and clean Med24, the primary multi-clinic / multi-region source.

    Structural notes handled here:

    * ``category_path`` is identical to ``category`` in every row, so it carries
      no extra information and is retained only as ``category_raw``.
    * ``price_from == 1`` marks a "starting from" price. These are kept with
      ``price_is_lower_bound = True`` and excluded from the primary exact-price
      target.
    * ``service_id`` is a listing-level key, not a service identifier, so it is
      not promoted to a canonical id.
    """
    df = pd.read_csv(
        RAW_FILES["med24"], dtype=str, keep_default_na=False, na_values=[""]
    )
    log.info("Med24 raw rows=%d cols=%d", *df.shape)

    out = pd.DataFrame(index=df.index)
    out["source"] = "med24"
    out["region"] = df["region"].str.strip()
    out["clinic"] = df["clinic"].str.strip()
    out["clinic_slug"] = df["clinic_slug"].str.strip()
    out["category"] = df["category"].str.strip()
    out["category_raw"] = df["category_path"].str.strip()
    out["group"] = df["group"].str.strip()
    out["service_raw"] = df["service"]
    out["service_normalized"] = normalize_series(df["service"])
    out["price_raw_text"] = df["price_text"]
    out["price"] = df["price"].map(parse_price)
    out["price_tier"] = "standard"
    out["source_record_key"] = df["service_id"]

    flags = classify_price_frame(out["price"], out["price_raw_text"])
    out = pd.concat([out, flags], axis=1)

    price_from = pd.to_numeric(df["price_from"], errors="coerce")
    out["price_is_lower_bound"] = price_from.eq(1).fillna(False)

    # service_id has 55 collisions in the raw file, so the row position is part
    # of the key to guarantee a unique, reproducible identifier.
    key = df[["clinic_slug", "service_id"]].assign(row_no=np.arange(len(df)))
    out["record_id"] = _record_id("med24", key)
    return _finalise(out)


# --------------------------------------------------------------------------- #
# MTM / BMTM  (resident vs non-resident price tiers)
# --------------------------------------------------------------------------- #


def _melt_tiers(
    df: pd.DataFrame,
    *,
    source: str,
    service_col: str,
    resident_col: str,
    non_resident_col: str,
    category: pd.Series,
    group: pd.Series | None = None,
    category_raw: pd.Series | None = None,
) -> pd.DataFrame:
    """Reshape a wide resident/non-resident price list into long format.

    Resident and non-resident prices are never averaged; each becomes its own
    observation carrying an explicit ``price_tier``.
    """
    base = pd.DataFrame({
        "service_raw": df[service_col],
        "category": category,
        "category_raw": category_raw if category_raw is not None else pd.NA,
        "group": group if group is not None else pd.NA,
        "row_no": np.arange(len(df)),
    })

    frames = []
    for tier, col in (("resident", resident_col), ("non_resident", non_resident_col)):
        part = base.copy()
        part["price_tier"] = tier
        part["price_raw_text"] = df[col]
        part["price"] = df[col].map(parse_price)
        frames.append(part)

    long = pd.concat(frames, ignore_index=True)
    long["source"] = source
    long["service_normalized"] = normalize_series(long["service_raw"])
    long["source_record_key"] = long["row_no"].astype(str)

    flags = classify_price_frame(long["price"], long["price_raw_text"])
    long = pd.concat([long, flags], axis=1)
    long["price_is_lower_bound"] = False

    long["record_id"] = _record_id(source, long[["row_no", "price_tier"]])
    return long


def _flag_tier_ratio_anomalies(long: pd.DataFrame) -> pd.DataFrame:
    """Flag rows whose non-resident / resident ratio is outside expected bounds.

    In both MTM and BMTM the intended multiplier is a near-constant 1.5. Rows
    that break it are almost certainly digit-drop parsing errors, but they are
    flagged rather than repaired: silently "fixing" a price would fabricate data.
    """
    wide = long.pivot_table(
        index="row_no", columns="price_tier", values="price", aggfunc="first"
    )
    if not {"resident", "non_resident"}.issubset(wide.columns):
        return long

    ratio = wide["non_resident"] / wide["resident"].replace(0, np.nan)
    bad = ratio[
        ratio.notna()
        & ((ratio < CLEANING.tier_ratio_min) | (ratio > CLEANING.tier_ratio_max))
    ].index

    mask = long["row_no"].isin(bad)
    long.loc[mask, "price_is_suspicious"] = True
    long.loc[mask, "suspicion_reason"] = long.loc[mask, "suspicion_reason"].fillna(
        "tier_ratio_anomaly"
    )
    log.info("%s: flagged %d rows (%d services) with tier-ratio anomalies",
             long["source"].iloc[0], int(mask.sum()), len(bad))
    return long


def load_mtm() -> pd.DataFrame:
    """Load MTM: a single-provider price list with resident/non-resident tiers.

    MTM has no clinic or region column; both are left missing rather than being
    imputed to Tashkent, which the source does not state.
    """
    df = pd.read_excel(RAW_FILES["mtm"], dtype=str)
    log.info("MTM raw rows=%d cols=%d", *df.shape)

    long = _melt_tiers(
        df,
        source="mtm",
        service_col="nomi",
        resident_col="rezident",
        non_resident_col="norezident",
        category=df["category"].str.strip(),
        group=df["subgroup"].str.strip(),
        category_raw=df["category"].str.strip(),
    )
    long["clinic"] = "MTM (single-provider price list)"
    long = _flag_tier_ratio_anomalies(long)
    return _finalise(long)


def load_bmtm() -> pd.DataFrame:
    """Load BMTM: a specialized paediatric/surgical provider price list.

    The ``category`` column in this file is a parsing artifact and is discarded
    as a taxonomy:

    * 43 rows carry the literal header string ``"Название услуги"``;
    * 974 rows repeat the service name itself;
    * the remaining values are *other rows' service names* carried forward by
      the scraper.

    Every distinct non-header category value is also a service name in the same
    file, which confirms the carry-forward. ``category`` is therefore set to
    missing and the raw value preserved in ``category_raw`` for later forensics.
    """
    df = pd.read_excel(RAW_FILES["bmtm"], dtype=str)
    log.info("BMTM raw rows=%d cols=%d", *df.shape)

    raw_cat = df["category"].str.strip()
    service = df["service"].str.strip()

    header_artifact = raw_cat.eq(CLEANING.bmtm_category_artifact)
    echoes_service = raw_cat.eq(service)
    carried_forward = raw_cat.isin(set(service.dropna())) & ~echoes_service

    log.info(
        "BMTM category diagnosis: header=%d echo_service=%d carried_forward=%d other=%d",
        int(header_artifact.sum()), int(echoes_service.sum()),
        int(carried_forward.sum()),
        int((~header_artifact & ~echoes_service & ~carried_forward).sum()),
    )

    # No BMTM category value survives as a legitimate taxonomy label.
    category = pd.Series(pd.NA, index=df.index, dtype="object")

    long = _melt_tiers(
        df,
        source="bmtm",
        service_col="service",
        resident_col="rezident",
        non_resident_col="nerezident",
        category=category,
        category_raw=raw_cat,
    )
    long["clinic"] = "BMTM (single-provider price list)"
    long = _flag_tier_ratio_anomalies(long)
    return _finalise(long)


# --------------------------------------------------------------------------- #
# Vitros (standalone)
# --------------------------------------------------------------------------- #


def load_vitros() -> pd.DataFrame:
    """Load standalone Vitros laboratory price list.

    Retained as a supplementary / validation dataset only. Its overlap with the
    Med24 "Vitros Diagnostics" listing is quantified in
    :mod:`src.cleaning.duplication`.
    """
    df = pd.read_excel(RAW_FILES["vitros"], dtype=str)
    log.info("Vitros raw rows=%d cols=%d", *df.shape)

    out = pd.DataFrame(index=df.index)
    out["source"] = "vitros"
    out["clinic"] = "Vitros Diagnostics (standalone list)"
    out["category"] = df["category"].str.strip()
    out["category_raw"] = df["category"].str.strip()
    out["service_raw"] = df["name"]
    out["service_normalized"] = normalize_series(df["name"])
    out["price_raw_text"] = df["price"]
    out["price"] = df["price"].map(parse_price)
    out["price_tier"] = "standard"
    out["source_record_key"] = df["code"]

    flags = classify_price_frame(out["price"], out["price_raw_text"])
    out = pd.concat([out, flags], axis=1)
    out["price_is_lower_bound"] = False
    out["record_id"] = _record_id(
        "vitros", pd.DataFrame({"i": np.arange(len(df)), "n": df["name"]})
    )
    return _finalise(out)


# --------------------------------------------------------------------------- #
# Junk detection (applies to every source)
# --------------------------------------------------------------------------- #


def flag_junk_services(df: pd.DataFrame) -> pd.DataFrame:
    """Mark rows whose service text is not a service (phone numbers, blanks)."""
    junk = df["service_normalized"].map(is_junk_service)
    df.loc[junk, "price_is_suspicious"] = True
    df.loc[junk, "suspicion_reason"] = df.loc[junk, "suspicion_reason"].fillna(
        "junk_service_text"
    )
    if junk.any():
        log.info("flagged %d junk service rows", int(junk.sum()))
    return df


def flag_repeat_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Mark rows that repeat an existing (clinic, service, tier) combination.

    These are near-duplicate listings — the same service published by the same
    clinic under two categories, sometimes at different prices. They are kept,
    because discarding them would silently pick a winner, but they must be
    grouped together when splitting train/test or they leak.
    """
    key = ["source", "clinic", "service_normalized", "price_tier"]
    df["is_repeat_listing"] = df.duplicated(key, keep="first")
    n = int(df["is_repeat_listing"].sum())
    if n:
        log.info("%s: %d repeat listings flagged", df["source"].iloc[0], n)
    return df
