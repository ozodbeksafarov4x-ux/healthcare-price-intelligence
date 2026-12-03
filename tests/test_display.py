"""Tests for :mod:`src.display` — service labels shown to users.

The property that matters here is *no invention*: the label may be partly
Russian, but it must never contain a medical term the vocabulary did not
license. Every test below is either an exact-vocabulary case or a
does-not-corrupt case.
"""

from __future__ import annotations

import pytest

from src.display import LAB, MODALITY, bilingual, display_name


class TestRussianIsThePublishedName:
    def test_russian_returns_published_not_canonical(self):
        # The whole reason this module exists: "оак" is a matching key.
        assert display_name("оак", "Общий анализ крови", "ru") == "Общий анализ крови"

    def test_russian_falls_back_to_canonical_when_no_original(self):
        assert display_name("оак", None, "ru") == "оак"


class TestLaboratoryTerms:
    @pytest.mark.parametrize("canon,uz,en", [
        ("оак", "Umumiy qon tahlili", "Complete blood count"),
        ("оам", "Umumiy siydik tahlili", "Urinalysis"),
        ("глюкоза", "Glyukoza", "Glucose"),
        ("экг", "EKG", "ECG"),
    ])
    def test_exact_terms(self, canon, uz, en):
        assert display_name(canon, canon, "uz") == uz
        assert display_name(canon, canon, "en") == en


class TestCompositional:
    def test_modality_plus_anatomy(self):
        assert display_name("узи щитовидной железы", None, "en") == \
            "Ultrasound — thyroid"
        assert display_name("мрт головного мозга", None, "uz") == \
            "MRT — bosh miya"

    def test_unknown_anatomy_keeps_russian_remainder(self):
        # Half-translated beats both guessing and giving up — and the
        # untranslated half is still the clinic's own wording.
        out = display_name("узи какого-то неизвестного органа", None, "en")
        assert out.startswith("Ultrasound — ")
        assert "неизвестного" in out

    def test_qualifier_is_bracketed(self):
        out = display_name("мрт головного мозга с контрастом", None, "en")
        assert "with contrast" in out and "MRI — brain" in out


class TestGeneralPass:
    def test_specialist_nominative(self):
        assert display_name("кардиолог", "Кардиолог", "en") == "Cardiologist"

    def test_leading_word_must_translate(self):
        # "Ромашка кардиолога" would read as a bug half-translated, so the
        # published name is kept instead.
        out = display_name("зззз кардиолога", "Зззз кардиолога", "en")
        assert out == "Зззз кардиолога"

    def test_acronyms_keep_their_capitals_mid_phrase(self):
        assert display_name("оак + соэ", None, "en") == "Complete blood count + ESR"

    def test_self_echo_is_collapsed(self):
        # "Общий анализ крови (ОАК)" canonicalises to "оак (оак)"; translating
        # both halves would repeat the same term.
        assert display_name("оак (оак)", None, "en") == "Complete blood count"

    def test_specimen_context_phrase(self):
        assert display_name("глюкоза в крови", None, "en") == "Glucose in blood"


class TestNoInvention:
    def test_unknown_name_is_returned_unchanged(self):
        raw = "Совершенно неизвестная процедура XYZ"
        assert display_name("совершенно неизвестная штука", raw, "en") == raw
        assert display_name("совершенно неизвестная штука", raw, "uz") == raw

    def test_every_vocabulary_entry_has_both_languages(self):
        for table in (MODALITY, LAB):
            for key, pair in table.items():
                assert len(pair) == 2, key
                assert all(isinstance(v, str) and v.strip() for v in pair), key

    def test_empty_input_does_not_crash(self):
        assert display_name("", "", "en") == ""
        assert display_name("", None, "uz") == ""


class TestBilingual:
    def test_secondary_is_empty_when_identical(self):
        label, secondary = bilingual("нечто", "Нечто", "ru")
        assert secondary == ""

    def test_secondary_carries_the_published_name(self):
        label, secondary = bilingual("оак", "Общий анализ крови", "en")
        assert label == "Complete blood count"
        assert secondary == "Общий анализ крови"
