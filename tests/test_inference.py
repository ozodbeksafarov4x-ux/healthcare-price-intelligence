"""End-to-end tests for the served prediction pipeline.

These run against the real saved artifacts and are skipped when the model has
not been trained, so a fresh clone still has a green suite before ``train.py``
has been run.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.config import MODELS_DIR, PROCESSED_DIR, read_json

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "final_model.joblib").exists()
    or not (PROCESSED_DIR / "reference_data.parquet").exists(),
    reason="trained artifacts not present; run `python train.py` first",
)


@pytest.fixture(scope="module")
def engine():
    from src.models.inference import PriceIntelligence
    return PriceIntelligence()


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #

def test_estimate_returns_a_sane_positive_price(engine):
    e = engine.estimate("УЗИ щитовидной железы", "г. Ташкент")
    assert e.expected_price > 0
    assert np.isfinite(e.expected_price)
    # A thyroid ultrasound is not 100 UZS and not 100M UZS.
    assert 20_000 < e.expected_price < 5_000_000


def test_interval_brackets_the_point_estimate(engine):
    e = engine.estimate("МРТ головного мозга", "г. Ташкент")
    assert e.range_low <= e.expected_price <= e.range_high
    assert e.range_low >= 0


def test_contrast_variant_is_priced_higher(engine):
    """A medically meaningful modifier must move the estimate, not be ignored."""
    plain = engine.estimate("МРТ головного мозга", "г. Ташкент")
    contrast = engine.estimate("МРТ головного мозга с контрастом", "г. Ташкент")
    assert contrast.expected_price > plain.expected_price


def test_unseen_service_still_produces_an_estimate(engine):
    """78% of services are singletons, so novel input is the normal case."""
    e = engine.estimate(
        "Экспериментальная роботизированная процедура неизвестного типа XYZ",
        "г. Ташкент")
    assert e.expected_price > 0
    assert e.confidence in ("very_low", "low", "medium", "high")


def test_confidence_degrades_without_supporting_data(engine):
    known = engine.estimate("Общий анализ крови", "г. Ташкент")
    obscure = engine.estimate("Zzz неизвестная услуга qqq 12345", "г. Ташкент")
    rank = {"very_low": 0, "low": 1, "medium": 2, "high": 3}
    assert rank[obscure.confidence] <= rank[known.confidence]


def test_normalization_is_applied_to_free_text_input(engine):
    """Differently formatted spellings of one service must agree."""
    a = engine.estimate("УЗИ  щитовидной   железы", "г. Ташкент")
    b = engine.estimate("узи щитовидной железы", "г. Ташкент")
    assert a.service_canonical == b.service_canonical
    assert np.isclose(a.expected_price, b.expected_price)


def test_estimate_is_deterministic(engine):
    a = engine.estimate("Общий анализ крови", "г. Ташкент")
    b = engine.estimate("Общий анализ крови", "г. Ташкент")
    assert a.expected_price == b.expected_price
    assert a.range_low == b.range_low


def test_estimate_is_serialisable(engine):
    d = engine.estimate("Общий анализ крови", "г. Ташкент").to_dict()
    json.dumps(d)  # must not raise
    assert set(d) >= {"expected_price", "range_low", "range_high",
                      "comparable_observations", "confidence"}


# --------------------------------------------------------------------------- #
# Checking
# --------------------------------------------------------------------------- #

def test_check_flags_an_absurd_price(engine):
    r = engine.check("Общий анализ крови", "г. Ташкент", 50_000_000)
    assert r.assessment in ("unusual", "highly_unusual")
    assert r.anomaly_score > 3


def test_check_accepts_a_market_price_as_typical(engine):
    e = engine.estimate("Общий анализ крови", "г. Ташкент")
    r = engine.check("Общий анализ крови", "г. Ташкент", e.expected_price)
    assert r.assessment == "typical"
    assert abs(r.pct_deviation) < 1


def test_check_is_symmetric_on_underpricing(engine):
    e = engine.estimate("МРТ головного мозга", "г. Ташкент")
    cheap = engine.check("МРТ головного мозга", "г. Ташкент",
                         e.expected_price / 20)
    assert cheap.anomaly_score < 0
    assert cheap.assessment in ("unusual", "highly_unusual")


def test_interpretation_never_claims_overcharging(engine):
    """The public-facing wording must not assert wrongdoing."""
    banned = ["overcharg", "overpric", "rip-off", "ripoff", "scam", "cheating",
              "unfair", "fraud"]
    for price in (10_000, 500_000, 90_000_000):
        r = engine.check("МРТ головного мозга", "г. Ташкент", price)
        text = r.interpretation.lower()
        assert not any(b in text for b in banned), f"'{text}' asserts wrongdoing"


def test_check_is_serialisable(engine):
    json.dumps(engine.check("Общий анализ крови", "г. Ташкент", 100_000).to_dict())


# --------------------------------------------------------------------------- #
# Lookup helpers
# --------------------------------------------------------------------------- #

def test_service_search_returns_relevant_hits(engine):
    hits = engine.search_services("мрт голов", limit=5)
    assert hits
    assert all("мрт" in h for h in hits)


def test_reference_vocabularies_are_populated(engine):
    assert len(engine.regions) == 9
    assert len(engine.clinics) > 300
    assert len(engine.categories) == 50


# --------------------------------------------------------------------------- #
# Artifact integrity
# --------------------------------------------------------------------------- #

def test_all_expected_artifacts_exist():
    for name in ("final_model.joblib", "clinic_blind_model.joblib",
                 "conformal.json", "anomaly.json", "feature_config.json",
                 "metadata.json"):
        assert (MODELS_DIR / name).exists(), f"missing artifact: {name}"


def test_metadata_records_honest_split_sizes():
    meta = read_json(MODELS_DIR / "metadata.json")
    assert meta["rows_train"] + meta["rows_calibration"] + meta["rows_test"] \
        == meta["rows_total"]
    assert meta["interval"]["coverage"] > 70  # calibration did not collapse
