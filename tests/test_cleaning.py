"""Unit tests for the Phase 2A cleaning rules.

These cover the transformations that decide which observations reach the model,
because a silent bug there would invalidate every downstream metric.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.cleaning.prices import classify_price, classify_price_frame, is_price_on_request, parse_price
from src.cleaning.text import is_junk_service, normalize_service_text


# --------------------------------------------------------------------------- #
# Price parsing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw,expected", [
    ("320 000 сум", 320000.0),
    ("320 000 сум", 320000.0),          # non-breaking space
    ("1 430 000", 1430000.0),
    ("150000", 150000.0),
    (150000, 150000.0),
    (150000.0, 150000.0),
    ("1 234,567", 1234567.0),           # comma is a thousands separator here
    ("цена по запросу", None),
    ("Цена по запросу", None),
    ("", None),
    (None, None),
    (float("nan"), None),
])
def test_parse_price(raw, expected):
    assert parse_price(raw) == expected


def test_price_on_request_detection():
    assert is_price_on_request("цена по запросу")
    assert is_price_on_request("  ЦЕНА ПО ЗАПРОСУ ")
    assert not is_price_on_request("320 000 сум")
    assert not is_price_on_request(None)


# --------------------------------------------------------------------------- #
# Price classification rules
# --------------------------------------------------------------------------- #

def test_normal_price_is_available_and_clean():
    f = classify_price(320000.0, "320 000 сум")
    assert f.available and not f.suspicious
    assert f.unavailable_reason is None and f.review_flag is None


def test_price_on_request_is_unavailable_not_zero():
    f = classify_price(None, "цена по запросу")
    assert not f.available
    assert f.unavailable_reason == "price_on_request"
    assert not f.suspicious


def test_zero_is_never_a_free_service():
    """Zeros in this data are price-on-request placeholders, not free care."""
    f = classify_price(0.0, "цена по запросу")
    assert not f.available
    assert f.unavailable_reason == "zero_placeholder"
    assert f.suspicious


def test_negative_price_rejected():
    f = classify_price(-5000.0, "-5000")
    assert not f.available and f.suspicious
    assert f.suspicion_reason == "negative_price"


def test_one_som_covid_placeholder_is_suspicious():
    f = classify_price(1.0, "1 сум")
    assert f.available          # a number was parsed
    assert f.suspicious         # but it is not a real market price
    assert f.suspicion_reason == "implausibly_low"


def test_genuine_cheap_service_at_floor_is_kept():
    """1 000 UZS services (e.g. a single leech) are real and must survive."""
    f = classify_price(1000.0, "1 000 сум")
    assert f.available and not f.suspicious


def test_high_value_price_is_flagged_not_excluded():
    """125M UZS penile implants are genuine; truncating them would bias the target."""
    f = classify_price(125_000_000.0, "125 000 000 сум")
    assert f.available and not f.suspicious
    assert f.review_flag == "high_value"


def test_classify_frame_matches_scalar():
    prices = pd.Series([320000.0, None, 0.0, 1.0, 125_000_000.0])
    texts = pd.Series(["320 000 сум", "цена по запросу", "цена по запросу", "1 сум", "x"])
    out = classify_price_frame(prices, texts)
    assert out["price_available"].tolist() == [True, False, False, True, True]
    assert out["price_unavailable_reason"].tolist()[1] == "price_on_request"
    assert out["price_unavailable_reason"].tolist()[2] == "zero_placeholder"
    assert out["price_is_suspicious"].tolist() == [False, False, True, True, False]
    assert out["review_flag"].tolist()[4] == "high_value"


# --------------------------------------------------------------------------- #
# Text normalization
# --------------------------------------------------------------------------- #

def test_normalization_collapses_formatting_noise():
    assert normalize_service_text("  МРТ   головного  мозга ") == "мрт головного мозга"
    assert normalize_service_text("Check-up «Печень»") == 'check-up "печень"'
    assert normalize_service_text("Ёлка") == "елка"


def test_normalization_preserves_medical_distinctions():
    """The clinically meaningful modifiers must survive normalization."""
    a = normalize_service_text("МРТ головного мозга")
    b = normalize_service_text("МРТ головного мозга с контрастом")
    c = normalize_service_text("Детский массаж 1-4 года")
    d = normalize_service_text("Детский массаж 8-12 лет")
    assert a != b and c != d
    assert "с контрастом" in b
    assert "1-4" in c and "8-12" in d


def test_normalization_handles_missing():
    assert normalize_service_text(None) is None
    assert normalize_service_text("   ") is None


def test_junk_service_detection():
    assert is_junk_service("+998 (71) 203-00-77")
    assert is_junk_service("---")
    assert is_junk_service(None)
    assert not is_junk_service("общий анализ крови")
    assert not is_junk_service("узи 1 области")
