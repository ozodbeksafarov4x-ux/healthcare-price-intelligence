"""Central configuration: paths, constants, and cleaning thresholds.

Everything path- or rule-related lives here so that no module hard-codes a
filesystem location or a magic number.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
RESULTS_DIR: Path = REPORTS_DIR / "results"

MODELS_DIR: Path = PROJECT_ROOT / "models"

RAW_FILES: dict[str, Path] = {
    "med24": RAW_DIR / "med24_services_22_08_2026_13_16.csv",
    "mtm": RAW_DIR / "mtm_narxnoma_14_07_2026_17_49.xlsx",
    "bmtm": RAW_DIR / "bmtm_narxnoma_21_08_2026_15_24.xlsx",
    "vitros": RAW_DIR / "vitros_results_21_08_2026_14_58.xlsx",
}

RANDOM_SEED: int = 42


# --------------------------------------------------------------------------- #
# Cleaning rules
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CleaningConfig:
    """Explicit, documented thresholds for the price-cleaning stage.

    Every rule that removes or reclassifies an observation is represented here
    rather than being buried inside a function body, so the rule set can be
    reviewed and version-controlled independently of the code that applies it.
    """

    # Strings that indicate a price is deliberately not published.
    price_on_request_markers: tuple[str, ...] = (
        "цена по запросу",
        "narxi so'rov bo'yicha",
        "по запросу",
    )

    # Any positive price strictly below this is treated as a placeholder /
    # parsing artifact rather than a genuine market price. Calibrated from the
    # observed Med24 distribution: the next-lowest genuine price sits three
    # orders of magnitude above these values.
    implausible_price_floor: float = 1_000.0

    # Prices at or above this are retained but flagged for manual review.
    high_price_review_threshold: float = 50_000_000.0

    # BMTM emits this literal header string as a category value.
    bmtm_category_artifact: str = "Название услуги"

    # Expected non-resident / resident multiplier for MTM and BMTM. Rows whose
    # ratio falls outside these bounds are flagged as tier anomalies (never
    # silently repaired).
    tier_ratio_min: float = 1.0
    tier_ratio_max: float = 2.5

    # Vitros standalone is excluded from the primary modelling frame because it
    # duplicates the Med24 "Vitros Diagnostics" listing at identical prices.
    med24_vitros_clinic: str = "Vitros Diagnostics"

    # Regex fragments identifying scraped rows that are not services at all
    # (phone numbers, addresses leaking into the service column).
    junk_service_patterns: tuple[str, ...] = (
        r"^\+?\d[\d\s()\-]{7,}$",  # phone numbers
        r"^\s*$",  # empty
    )


CLEANING = CleaningConfig()


# --------------------------------------------------------------------------- #
# Unified schema
# --------------------------------------------------------------------------- #

UNIFIED_COLUMNS: list[str] = [
    "record_id",
    "source",
    "region",
    "clinic",
    "clinic_slug",
    "category",
    "category_raw",
    "group",
    "service_raw",
    "service_normalized",
    "price",
    "price_raw_text",
    "price_tier",
    "price_available",
    "price_unavailable_reason",
    "price_is_lower_bound",
    "price_is_suspicious",
    "suspicion_reason",
    "review_flag",
    "is_repeat_listing",
    "usable_for_primary_model",
    "source_record_key",
]

#: Values permitted in ``price_tier``.
PRICE_TIERS: tuple[str, ...] = ("standard", "resident", "non_resident")

#: Values permitted in ``price_unavailable_reason``.
UNAVAILABLE_REASONS: tuple[str, ...] = (
    "price_on_request",
    "missing_in_source",
    "zero_placeholder",
)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a single stream handler attached."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for d in (INTERIM_DIR, PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# JSON I/O
# --------------------------------------------------------------------------- #


def write_json(path: Path, obj: object, **dumps_kwargs) -> None:
    """Write JSON as UTF-8, explicitly, on every platform.

    ``Path.write_text`` without an ``encoding`` uses the *locale* encoding,
    which on a default Windows install is cp1252. Every service name in this
    dataset is Cyrillic, so the reports wrote fine on Linux and then died on
    Windows with ``UnicodeEncodeError: 'charmap' codec can't encode character
    '\\u0433'``. Reports are also written with ``ensure_ascii=False`` so the
    Cyrillic stays readable rather than becoming ``\\uXXXX`` escapes, which
    makes the explicit encoding mandatory rather than merely tidy.
    """
    kwargs = {"ensure_ascii": False, "indent": 2, "default": str, **dumps_kwargs}
    path.write_text(json.dumps(obj, **kwargs), encoding="utf-8")


def read_json(path: Path) -> object:
    """Read UTF-8 JSON, explicitly. Counterpart to :func:`write_json`."""
    return json.loads(path.read_text(encoding="utf-8"))
