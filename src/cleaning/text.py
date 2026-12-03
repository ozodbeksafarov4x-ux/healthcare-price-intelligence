"""Conservative text normalization for healthcare service names.

Design principle for Phase 2A: normalization here is *lossless with respect to
medical meaning*. It removes only formatting noise (Unicode form, whitespace,
casing, quote style, decorative punctuation). It deliberately does NOT:

* strip parenthetical qualifiers (they often carry the body part / method),
* remove numbers (ages, test counts, categories, durations),
* expand or collapse abbreviations,
* transliterate between Cyrillic and Latin.

Those operations belong to Phase 2C (service matching), where each merge can be
scored and reviewed. Applying them here would destroy the distinctions the
project is required to preserve.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Characters that carry no medical meaning but vary between scrapes.
_QUOTE_MAP = str.maketrans({
    "«": '"', "»": '"', "“": '"', "”": '"', "„": '"',
    "‘": "'", "’": "'", "‚": "'",
    "–": "-", "—": "-", "−": "-", "‑": "-",
    " ": " ", " ": " ", " ": " ", "﻿": " ",
})

# Cyrillic ё/Ё is inconsistently typed; folding it is safe.
_YO_MAP = str.maketrans({"ё": "е", "Ё": "Е"})

_MULTISPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,;.)%])")
_SPACE_AFTER_OPEN = re.compile(r"\(\s+")


def normalize_service_text(value: object) -> str | None:
    """Normalize a raw service string without altering medical meaning.

    Parameters
    ----------
    value:
        Raw scraped service name. Non-string / missing values return ``None``.

    Returns
    -------
    str | None
        Lower-cased, Unicode-NFKC-normalized, whitespace-collapsed text.

    Examples
    --------
    >>> normalize_service_text("  МРТ  головного   мозга (с контрастом) ")
    'мрт головного мозга (с контрастом)'
    >>> normalize_service_text("Check-up «Печень»")
    'check-up "печень"'
    >>> normalize_service_text(None) is None
    True
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value)
    if not text.strip():
        return None

    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTE_MAP).translate(_YO_MAP)
    text = text.lower()
    text = _MULTISPACE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub("(", text)
    text = text.strip(" \t\n\r-–—·•|")

    return text or None


def normalize_series(series: pd.Series) -> pd.Series:
    """Vectorised wrapper around :func:`normalize_service_text`."""
    return series.map(normalize_service_text).astype("string")


_JUNK_RES = [re.compile(p) for p in (
    r"^\+?\d[\d\s()\-]{7,}$",
    r"^[\W_]+$",
)]


def is_junk_service(normalized: object) -> bool:
    """True when a normalized service string is clearly not a service.

    Catches scraper leakage such as phone numbers or punctuation-only cells.

    Examples
    --------
    >>> is_junk_service("+998 (71) 203-00-77")
    True
    >>> is_junk_service("общий анализ крови")
    False
    >>> is_junk_service(None)
    True
    """
    if normalized is None or (isinstance(normalized, float) and pd.isna(normalized)):
        return True
    text = str(normalized).strip()
    if not text:
        return True
    return any(rx.match(text) for rx in _JUNK_RES)
