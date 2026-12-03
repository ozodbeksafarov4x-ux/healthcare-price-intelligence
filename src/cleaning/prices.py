"""Price parsing and validation rules.

The rules implemented here are the ones agreed in the Phase 2A specification.
Each returns *flags* rather than dropping rows: nothing is deleted at this
stage, so that every exclusion remains auditable downstream.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CLEANING

_NON_NUMERIC = re.compile(r"[^\d.,-]")


def parse_price(value: object) -> float | None:
    """Parse a scraped price string or number into UZS as a float.

    Handles thin/non-breaking space thousand separators and a trailing
    currency word. Returns ``None`` when no number is present.

    Examples
    --------
    >>> parse_price("320 000 сум")
    320000.0
    >>> parse_price("1 430 000")
    1430000.0
    >>> parse_price("цена по запросу") is None
    True
    >>> parse_price(150000)
    150000.0
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().lower()
    if not text:
        return None
    if any(marker in text for marker in CLEANING.price_on_request_markers):
        return None

    cleaned = _NON_NUMERIC.sub("", text.replace(" ", "").replace(" ", ""))
    cleaned = cleaned.replace(" ", "")
    # A comma in this data is a thousands separator, never a decimal point.
    cleaned = cleaned.replace(",", "")
    if cleaned in {"", "-", "."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def is_price_on_request(text: object) -> bool:
    """True when the raw price text signals a deliberately unpublished price.

    Examples
    --------
    >>> is_price_on_request("Цена по запросу")
    True
    >>> is_price_on_request("320 000 сум")
    False
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return False
    low = str(text).strip().lower()
    return any(m in low for m in CLEANING.price_on_request_markers)


@dataclass(frozen=True)
class PriceFlags:
    """Result of validating a single parsed price."""

    available: bool
    unavailable_reason: str | None
    suspicious: bool
    suspicion_reason: str | None
    review_flag: str | None = None


def classify_price(
    parsed: float | None,
    raw_text: object,
    *,
    source_had_value: bool = True,
) -> PriceFlags:
    """Apply the Phase 2A availability and plausibility rules to one price.

    Rules
    -----
    1. Explicit "price on request" text  -> unavailable (``price_on_request``).
    2. Zero, whatever the text          -> unavailable (``zero_placeholder``).
       Zeros in this data are never genuinely free services.
    3. Missing with no marker           -> unavailable (``missing_in_source``).
    4. Negative                         -> unavailable + suspicious.
    5. 0 < price < floor                -> available but suspicious
       (``implausibly_low``); excluded from the primary model.
    6. price >= review threshold        -> available, NOT suspicious, but
       ``review_flag = high_value``. Inspection of these rows (implants,
       CRT-D devices, FoundationOne genomic panels) shows they are genuine
       high-cost procedures. Dropping them would truncate the target
       distribution, so they stay in the primary frame and are merely marked.

    Examples
    --------
    >>> classify_price(320000.0, "320 000 сум").available
    True
    >>> classify_price(None, "цена по запросу").unavailable_reason
    'price_on_request'
    >>> classify_price(0.0, "цена по запросу").unavailable_reason
    'zero_placeholder'
    >>> classify_price(1.0, "1 сум").suspicion_reason
    'implausibly_low'
    >>> f = classify_price(1.25e8, "125 000 000 сум")
    >>> f.suspicious, f.review_flag
    (False, 'high_value')
    """
    if parsed is not None and parsed < 0:
        return PriceFlags(False, "missing_in_source", True, "negative_price")

    if parsed == 0:
        return PriceFlags(False, "zero_placeholder", True, "zero_placeholder")

    if parsed is None:
        if is_price_on_request(raw_text):
            return PriceFlags(False, "price_on_request", False, None)
        return PriceFlags(False, "missing_in_source", False, None)

    if parsed < CLEANING.implausible_price_floor:
        return PriceFlags(True, None, True, "implausibly_low")

    if parsed >= CLEANING.high_price_review_threshold:
        return PriceFlags(True, None, False, None, "high_value")

    return PriceFlags(True, None, False, None)


def classify_price_frame(
    parsed: pd.Series,
    raw_text: pd.Series,
) -> pd.DataFrame:
    """Vectorised :func:`classify_price` over two aligned Series.

    Returns a DataFrame with columns ``price_available``,
    ``price_unavailable_reason``, ``price_is_suspicious``, ``suspicion_reason``,
    ``review_flag``.
    """
    on_request = raw_text.map(is_price_on_request)
    p = pd.to_numeric(parsed, errors="coerce")

    available = pd.Series(True, index=p.index)
    reason = pd.Series(pd.NA, index=p.index, dtype="string")
    suspicious = pd.Series(False, index=p.index)
    susp_reason = pd.Series(pd.NA, index=p.index, dtype="string")
    review = pd.Series(pd.NA, index=p.index, dtype="string")

    is_missing = p.isna()
    is_zero = p.eq(0)
    is_neg = p.lt(0)
    is_low = p.gt(0) & p.lt(CLEANING.implausible_price_floor)
    is_high = p.ge(CLEANING.high_price_review_threshold)

    available[is_missing | is_zero | is_neg] = False
    reason[is_missing & on_request] = "price_on_request"
    reason[is_missing & ~on_request] = "missing_in_source"
    reason[is_zero] = "zero_placeholder"
    reason[is_neg] = "missing_in_source"

    suspicious[is_zero | is_neg | is_low] = True
    susp_reason[is_zero] = "zero_placeholder"
    susp_reason[is_neg] = "negative_price"
    susp_reason[is_low] = "implausibly_low"
    review[is_high] = "high_value"

    return pd.DataFrame({
        "price_available": available,
        "price_unavailable_reason": reason,
        "price_is_suspicious": suspicious,
        "suspicion_reason": susp_reason,
        "review_flag": review,
    })
