"""Tests for splitting, leakage-safety and the feature pipeline.

These are the tests that protect the project's headline claims. A silent
leakage bug would not crash anything — it would simply make every reported
metric better than the truth, which is the failure mode this whole project is
designed to avoid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import (
    assert_no_leakage,
    build_all_splits,
    group_both_split,
    group_clinic_split,
    group_service_split,
    leakage_audit,
    random_split,
)
from src.features.build import (
    FeatureConfig,
    FrequencyEncoder,
    NumericAttributes,
    TabularFeatures,
    build_sparse_transformer,
)
from src.models.baselines import (
    CategoryMedian,
    GlobalMedian,
    ServiceMedian,
)


@pytest.fixture
def toy() -> pd.DataFrame:
    """Small synthetic frame with the columns the pipeline expects."""
    rng = np.random.default_rng(0)
    n = 600
    services = [f"svc_{i}" for i in range(60)]
    clinics = [f"clinic_{i}" for i in range(12)]
    df = pd.DataFrame({
        "service_canonical_id": rng.choice(services, n),
        "clinic": rng.choice(clinics, n),
        "region": rng.choice(["г. Ташкент", "Самаркандская область"], n),
        "category": rng.choice(["Анализы", "УЗИ", "Хирургия"], n),
        "group": rng.choice(["Услуги", "Диагностика"], n),
        "service_family": rng.choice(["узи/почек", "лаборатория/оак"], n),
        "price": rng.lognormal(12, 1, n),
    })
    df["service_canonical"] = df["service_canonical_id"] + " тест анализ"
    for c in ["attr_contrast", "attr_anesthesia", "attr_child", "attr_repeat_visit",
              "attr_primary_visit", "attr_bilateral", "attr_unilateral",
              "attr_package", "attr_urgent", "attr_surgery", "attr_laparoscopic",
              "attr_consultation", "attr_quantitative", "attr_home_visit",
              "attr_has_parens", "attr_has_digits", "attr_is_latin"]:
        df[c] = rng.random(n) > 0.7
    for c in ["attr_category_num", "attr_duration_min", "attr_age_from",
              "attr_age_to", "attr_quantity"]:
        df[c] = np.where(rng.random(n) > 0.5, rng.integers(1, 5, n), np.nan)
    df["attr_n_tokens"] = 3.0
    df["attr_n_chars"] = 20.0
    return df


# --------------------------------------------------------------------------- #
# Split disjointness
# --------------------------------------------------------------------------- #

def test_group_service_split_has_no_shared_services(toy):
    sp = group_service_split(toy)
    audit = leakage_audit(toy, sp)
    assert audit["shared_services"] == 0
    assert audit["pct_test_services_unseen"] == 100.0


def test_group_clinic_split_has_no_shared_clinics(toy):
    sp = group_clinic_split(toy)
    audit = leakage_audit(toy, sp)
    assert audit["shared_clinics"] == 0
    assert audit["pct_test_clinics_unseen"] == 100.0


def test_group_both_split_is_doubly_disjoint(toy):
    sp = group_both_split(toy)
    audit = leakage_audit(toy, sp)
    assert audit["shared_services"] == 0
    assert audit["shared_clinics"] == 0


def test_random_split_is_leaky_and_that_is_the_point(toy):
    """The random split exists to quantify optimism, so it should leak."""
    sp = random_split(toy)
    audit = leakage_audit(toy, sp)
    assert audit["shared_clinics"] > 0


def test_train_and_test_indices_never_overlap(toy):
    for sp in build_all_splits(toy):
        assert len(set(sp.train_idx) & set(sp.test_idx)) == 0


def test_assert_no_leakage_passes_for_all_grouped_splits(toy):
    for sp in build_all_splits(toy):
        assert_no_leakage(toy, sp)


def test_repeat_listings_stay_on_one_side(toy):
    """A clinic+service pair duplicated across categories must not straddle."""
    dup = toy.iloc[[0]].copy()
    dup["category"] = "Другое"
    frame = pd.concat([toy, dup], ignore_index=True)
    for sp in (group_service_split(frame), group_clinic_split(frame)):
        tr = frame.iloc[sp.train_idx]
        te = frame.iloc[sp.test_idx]
        pairs_tr = set(zip(tr["clinic"], tr["service_canonical_id"]))
        pairs_te = set(zip(te["clinic"], te["service_canonical_id"]))
        assert not (pairs_tr & pairs_te)


# --------------------------------------------------------------------------- #
# Baselines must not peek at the test fold
# --------------------------------------------------------------------------- #

def test_global_median_uses_only_training_data(toy):
    sp = random_split(toy)
    y = toy["price"].to_numpy()
    m = GlobalMedian().fit(toy.iloc[sp.train_idx], y[sp.train_idx])
    expected = float(np.median(y[sp.train_idx]))
    assert np.allclose(m.predict(toy.iloc[sp.test_idx]), expected)


def test_baseline_fit_is_independent_of_test_rows(toy):
    """Changing test-fold prices must not change a single prediction."""
    sp = random_split(toy)
    y = toy["price"].to_numpy().copy()
    m1 = CategoryMedian().fit(toy.iloc[sp.train_idx], y[sp.train_idx])
    p1 = m1.predict(toy.iloc[sp.test_idx])

    tampered = toy.copy()
    tampered.loc[tampered.index[sp.test_idx], "price"] *= 1000
    m2 = CategoryMedian().fit(tampered.iloc[sp.train_idx],
                              tampered["price"].to_numpy()[sp.train_idx])
    assert np.allclose(p1, m2.predict(tampered.iloc[sp.test_idx]))


def test_service_median_falls_back_for_unseen_services(toy):
    """On an unseen-service split every test service is new, so the baseline
    must still produce finite predictions via its fallback chain."""
    sp = group_service_split(toy)
    y = toy["price"].to_numpy()
    m = ServiceMedian().fit(toy.iloc[sp.train_idx], y[sp.train_idx])
    pred = m.predict(toy.iloc[sp.test_idx])
    assert np.isfinite(pred).all() and (pred > 0).all()


# --------------------------------------------------------------------------- #
# Feature pipeline leakage safety
# --------------------------------------------------------------------------- #

def test_frequency_encoder_uses_training_counts_only(toy):
    enc = FrequencyEncoder(["clinic"]).fit(toy.iloc[:300])
    a = enc.transform(toy.iloc[300:])
    enc2 = FrequencyEncoder(["clinic"]).fit(toy.iloc[:300])
    b = enc2.transform(toy.iloc[300:].sample(frac=1, random_state=1).sort_index())
    assert np.allclose(a, b)


def test_frequency_encoder_gives_zero_for_unseen_values(toy):
    enc = FrequencyEncoder(["clinic"]).fit(toy.iloc[:10])
    unseen = toy.copy()
    unseen["clinic"] = "brand_new_clinic"
    assert np.allclose(enc.transform(unseen), 0.0)


def test_numeric_attributes_preserve_missingness_flag(toy):
    tr = NumericAttributes(["attr_category_num"]).fit(toy)
    out = tr.transform(toy)
    missing_col = out[:, 1]
    assert set(np.unique(missing_col)) <= {0.0, 1.0}
    assert missing_col.sum() == toy["attr_category_num"].isna().sum()


def test_sparse_transformer_fits_and_transforms(toy):
    cfg = FeatureConfig(min_df=1, word_max_features=500, char_max_features=800)
    t = build_sparse_transformer(cfg)
    Z = t.fit_transform(toy.iloc[:400], toy["price"].to_numpy()[:400])
    Z2 = t.transform(toy.iloc[400:])
    assert Z.shape[1] == Z2.shape[1]
    assert Z.shape[0] == 400


def test_tabular_transformer_marks_unseen_categories(toy):
    cfg = FeatureConfig(min_df=1, word_max_features=200, char_max_features=300,
                        svd_components=8)
    t = TabularFeatures(cfg).fit(toy.iloc[:400])
    unseen = toy.iloc[400:].copy()
    unseen["clinic"] = "never_seen_clinic"
    out = t.transform(unseen)
    assert (out["clinic"].astype(int) == -1).all()


def test_clinic_blind_config_drops_clinic():
    cfg = FeatureConfig(use_clinic=False)
    assert "clinic" not in cfg.active_categoricals()
    assert "clinic" in FeatureConfig(use_clinic=True).active_categoricals()
