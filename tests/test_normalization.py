"""Tests for service normalization, attribute extraction and clustering guards.

The clustering guards get the most attention here because a false merge is the
single most damaging silent failure in this project: it blends the price
distributions of two different medical services and corrupts every downstream
statistic without raising an error anywhere.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.matching.cluster import _guard_key, tokens_mutually_cover, tokens_of
from src.matching.normalize import (
    apply_abbreviations,
    assign_family,
    canonicalize,
    extract_attributes,
    fix_homoglyphs,
    strip_catalogue_noise,
)


# --------------------------------------------------------------------------- #
# Homoglyph repair
# --------------------------------------------------------------------------- #

def test_homoglyph_cyrillic_inside_latin_word():
    """Real case from the data: 'ureаplasma' carries a Cyrillic 'а'."""
    assert fix_homoglyphs("anti-ureаplasma") == "anti-ureaplasma"
    assert fix_homoglyphs("prolaсtin") == "prolactin"


def test_homoglyph_leaves_pure_scripts_alone():
    assert fix_homoglyphs("мрт головного мозга") == "мрт головного мозга"
    assert fix_homoglyphs("brucella abortus") == "brucella abortus"


# --------------------------------------------------------------------------- #
# Abbreviations
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw,expected_fragment", [
    ("узд щитовидной железы", "узи"),
    ("а-тела к токсоплазме", "антитела"),
    ("chlamydia trachomatis jg g", "ig"),
    ("общий анализ крови", "оак"),
    ("посев мочи", "бакпосев"),
])
def test_abbreviation_unification(raw, expected_fragment):
    assert expected_fragment in apply_abbreviations(raw)


# --------------------------------------------------------------------------- #
# Catalogue noise
# --------------------------------------------------------------------------- #

def test_strips_catalogue_prefix():
    assert strip_catalogue_noise("ал-004-ж e80 - эпителий козы") == "e80 - эпителий козы"
    assert strip_catalogue_noise("бак-002 исследование мочи") == "исследование мочи"


def test_does_not_eat_ordinary_text_with_numbers():
    """Regression: an earlier pattern turned 'ээг ночной 30 минут' into 'мин'."""
    out = canonicalize("ЭЭГ ночной 30 минут")
    assert "ээг" in out and "ночной" in out and "30" in out


def test_strips_analyser_model_suffix():
    assert "модель" not in strip_catalogue_noise("онкомаркер (ca-242) ихла / модель: х-3")


# --------------------------------------------------------------------------- #
# Medical distinctions must survive
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("a,b", [
    ("МРТ головного мозга", "МРТ головного мозга с контрастом"),
    ("Детский массаж 1-4 года", "Детский массаж 8-12 лет"),
    ("Удаление зуба без анестезии", "Удаление зуба под наркозом"),
    ("Гепатит А", "Гепатит В"),
    ("Первичная консультация кардиолога", "Повторная консультация кардиолога"),
])
def test_canonicalization_preserves_meaning(a, b):
    assert canonicalize(a) != canonicalize(b)


# --------------------------------------------------------------------------- #
# Attributes
# --------------------------------------------------------------------------- #

def test_attribute_extraction():
    s = pd.Series([
        "мрт головного мозга с контрастом",
        "удаление зуба под наркозом",
        "детский массаж 1-4 года",
        "узи щитовидной железы",
        "лечение 3 категория сложности",
    ])
    a = extract_attributes(s)
    assert a["attr_contrast"].tolist() == [True, False, False, False, False]
    assert a["attr_anesthesia"].tolist() == [False, True, False, False, False]
    assert a["attr_child"].tolist() == [False, False, True, False, False]
    assert a["attr_age_from"].iloc[2] == 1 and a["attr_age_to"].iloc[2] == 4
    assert a["attr_category_num"].iloc[4] == 3


def test_attribute_missing_is_nan_not_zero():
    """Absence of a stated attribute must stay distinguishable from a zero value."""
    a = extract_attributes(pd.Series(["узи почек"]))
    assert pd.isna(a["attr_category_num"].iloc[0])
    assert pd.isna(a["attr_duration_min"].iloc[0])


# --------------------------------------------------------------------------- #
# Families
# --------------------------------------------------------------------------- #

def test_family_assignment_is_not_degenerate():
    """Regression: families were once all 'узи/узи' because the head token
    repeated the modality."""
    assert assign_family("узи щитовидной железы") == "узи/щитовидной"
    assert assign_family("мрт головного мозга") == "мрт/головного"


def test_family_groups_related_services():
    a = assign_family(canonicalize("МРТ головного мозга"))
    b = assign_family(canonicalize("МРТ головного мозга с контрастом"))
    assert a == b, "contrast variants belong to the same family even though " \
                   "they are different services"


# --------------------------------------------------------------------------- #
# Clustering guards — the critical safety tests
# --------------------------------------------------------------------------- #

def test_token_guard_blocks_subset_absorption():
    """The token_set_ratio failure mode: a short name swallowing longer ones."""
    assert not tokens_mutually_cover("антитела", "антитела к вирусу гепатита с")
    assert not tokens_mutually_cover(
        "удаление вмс", "удаление доброкачественных опухолей свыше 10 см")
    assert not tokens_mutually_cover("анализ мочи", "анализ крови на пециломикоз")


def test_token_guard_blocks_different_diseases():
    assert not tokens_mutually_cover("гепатит а", "гепатит в")


def test_token_guard_blocks_similar_acronyms():
    """LDL vs VLDL differ by one character and are different lipoproteins."""
    assert not tokens_mutually_cover("холестерол лпнп", "холестерол лпонп")
    assert not tokens_mutually_cover("ig g", "ig m")


def test_token_guard_allows_formatting_variants():
    assert tokens_mutually_cover("бакпосев мочи", "бакпосев мочи.")
    assert tokens_mutually_cover("узи щитовидной железы", "узи железы щитовидной")
    assert tokens_mutually_cover("афп (альфа-фетопротеин)", "афп - альфа - фетопротеин")


def test_token_guard_allows_typos_in_long_words():
    assert tokens_mutually_cover(
        "билирубин общий прямой непрямой", "билирубин общий прямой непраямой")


def test_tokens_of_keeps_short_tokens():
    assert tokens_of("гепатит а") == ["гепатит", "а"]


def test_attribute_guard_separates_contrast_variants():
    """Two services that differ only by contrast must land in different blocks."""
    rows = extract_attributes(pd.Series([
        "мрт головного мозга", "мрт головного мозга с контрастом"]))
    assert _guard_key(rows.iloc[0]) != _guard_key(rows.iloc[1])


def test_attribute_guard_ignores_irrelevant_wording():
    rows = extract_attributes(pd.Series(["бакпосев мочи", "бакпосев мочи."]))
    assert _guard_key(rows.iloc[0]) == _guard_key(rows.iloc[1])
