"""Aggressive-but-safe service normalization and medical attribute extraction.

Three products, in increasing order of aggressiveness:

``service_normalized``
    Formatting-only (from :mod:`src.cleaning.text`). Preserved verbatim.

``service_canonical``
    Repairs *scraping and typing artifacts* that make identical services look
    different: mixed-script homoglyphs, abbreviation spelling, lab catalogue
    codes, equipment model suffixes, punctuation drift. Two strings are merged
    only when the difference carries no medical information.

``service_family``
    A deliberately coarse bucket (modality + primary anatomical/analyte token)
    used for hierarchical fallback when a service has too few observations to
    support an estimate of its own.

Safety principle
----------------
Every rule here is a *whitelist*: it rewrites a specific known artifact. There
is no generic "strip everything in parentheses" or "drop all numbers" step,
because in this data parentheses and numbers routinely carry the distinguishing
attribute (``(с контрастом)``, ``1-4 года``, ``3 категория``). Attributes that
change the meaning are additionally extracted into explicit boolean columns so
that a model can use them directly rather than hoping to infer them from text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from src.cleaning.text import normalize_service_text
from src.config import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 1. Homoglyph repair
# --------------------------------------------------------------------------- #

# Cyrillic letters that are visually identical to Latin ones. Scrapers and
# manual data entry mix them constantly ("prolaсtin" with a Cyrillic 'с').
_CYR_TO_LAT = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "к": "k", "в": "b", "н": "h", "м": "m", "т": "t",
})
_LAT_TO_CYR = str.maketrans({
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х",
    "k": "к", "b": "в", "h": "н", "m": "м", "t": "т",
})

_CYR = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
_LAT = set("abcdefghijklmnopqrstuvwxyz")
# Letters that exist only in one script and therefore identify a word's script.
_CYR_ONLY = _CYR - set("аеорсухквнмт")
_LAT_ONLY = _LAT - set("aeopcyxkbhmt")

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def _fix_word_script(word: str) -> str:
    """Force a mixed-script word into whichever script unambiguously owns it.

    A word containing a Latin-only letter (``l``, ``s``, ``g``, ...) is Latin;
    one containing a Cyrillic-only letter (``я``, ``ж``, ``и``, ...) is Cyrillic.
    Ambiguous look-alike characters are converted to match. Words that are
    ambiguous in both directions are left untouched.
    """
    has_cyr_only = any(ch in _CYR_ONLY for ch in word)
    has_lat_only = any(ch in _LAT_ONLY for ch in word)
    if has_lat_only and not has_cyr_only:
        return word.translate(_CYR_TO_LAT)
    if has_cyr_only and not has_lat_only:
        return word.translate(_LAT_TO_CYR)
    return word


def fix_homoglyphs(text: str) -> str:
    """Repair mixed Cyrillic/Latin spellings inside individual words.

    Examples
    --------
    >>> fix_homoglyphs("anti-ureаplasma ig g")   # Cyrillic 'а' inside Latin word
    'anti-ureaplasma ig g'
    >>> fix_homoglyphs("пролактин (prolaсtin)")  # Cyrillic 'с' inside Latin word
    'пролактин (prolactin)'
    >>> fix_homoglyphs("мрт головного мозга")
    'мрт головного мозга'
    """
    return _WORD.sub(lambda m: _fix_word_script(m.group(0)), text)


# --------------------------------------------------------------------------- #
# 2. Abbreviation and spelling unification
# --------------------------------------------------------------------------- #

#: Whole-token rewrites. Left side is a regex matched with word boundaries.
#: Each entry unifies spellings of the *same* concept only.
_TOKEN_RULES: list[tuple[str, str]] = [
    # --- imaging modalities -------------------------------------------------
    (r"ултразвуков(ое|ая|ой)?\s+исследовани[ея]", "узи"),
    (r"ультразвуков(ое|ая|ой)?\s+исследовани[ея]", "узи"),
    (r"\bузд\b", "узи"),
    (r"\buzi\b", "узи"),
    (r"\bultrasound\b", "узи"),
    (r"магнитно[-\s]резонансная\s+томография", "мрт"),
    (r"\bmri\b", "мрт"),
    (r"мульти(спиральная|срезовая)\s+компьютерная\s+томография", "мскт"),
    (r"компьютерная\s+томография", "кт"),
    (r"\bct\b", "кт"),
    (r"\bmsct\b", "мскт"),
    (r"рентгенологическое\s+исследование", "рентгенография"),
    (r"\brg\b", "рентгенография"),
    (r"\bэхокг\b|\bэхо-кг\b|эхокардиограф(ия|ическое)", "эхокардиография"),
    (r"\bэкг\b|электрокардиограф(ия|ическое)", "экг"),
    (r"\bээг\b|электроэнцефалограф(ия|ическое)", "ээг"),
    # --- laboratory ---------------------------------------------------------
    (r"а[-\s]?тела", "антитела"),
    (r"\bат\b", "антитела"),
    (r"\bа/т\b", "антитела"),
    (r"\bанти[-\s]", "anti-"),
    (r"\bjg\b", "ig"),          # systematic 'i' -> 'j' transcription error
    (r"\blg\b", "ig"),          # capital-I read as lowercase-l
    (r"\bиммуноглобулин\b", "ig"),
    (r"\bпцр\b", "pcr"),
    (r"\bифа\b", "ифа"),
    (r"общий\s+анализ\s+крови", "оак"),
    (r"общий\s+анализ\s+мочи", "оам"),
    (r"биохимическ(ий|ое)\s+анализ", "биохимия"),
    (r"бак\.?\s?исслед\.?|бактериологическое\s+исследование", "бакпосев"),
    (r"\bпосев\b", "бакпосев"),
    # --- consultations ------------------------------------------------------
    (r"\bконсультация\b|\bприем\b|\bосмотр\b|\bqabuli\b", "консультация"),
    (r"врача[-\s]специалиста", "специалиста"),
    # --- units / connectors -------------------------------------------------
    (r"\bшт\.?\b", "шт"),
    (r"\bмин\.?\b|\bминут[аы]?\b", "мин"),
    (r"\bсеанс(ов|а)?\b", "сеанс"),
    (r"\bкатегори[ияйе]+\b|\bкат\.?\b", "категория"),
    (r"\bобласт[ьи]\b|\bобл\.?\b|\bзон[аы]\b", "область"),
]

_TOKEN_RULES_COMPILED = [(re.compile(p, re.UNICODE), r) for p, r in _TOKEN_RULES]


def apply_abbreviations(text: str) -> str:
    """Unify known abbreviation and spelling variants of the same concept.

    Examples
    --------
    >>> apply_abbreviations("узд щитовидной железы")
    'узи щитовидной железы'
    >>> apply_abbreviations("а-тела к токсоплазме")
    'антитела к токсоплазме'
    >>> apply_abbreviations("chlamydia trachomatis jg g")
    'chlamydia trachomatis ig g'
    >>> apply_abbreviations("общий анализ крови")
    'оак'
    """
    for rx, repl in _TOKEN_RULES_COMPILED:
        text = rx.sub(repl, text)
    return text


# --------------------------------------------------------------------------- #
# 3. Catalogue-noise removal
# --------------------------------------------------------------------------- #

#: Patterns that are provably clinic-internal bookkeeping, not service meaning.
_NOISE_RULES: list[tuple[str, str]] = [
    # Internal catalogue prefixes: "ал-004-ж", "па-ифа-050-ж", "cito-010-ж",
    # "бак-002". The hyphen is required: without it the pattern would eat
    # ordinary text such as "ээг ночной 30 минут".
    (r"^(?:[a-zа-я]{2,6}-){1,3}\d{2,4}(?:-[а-яa-z])?(?=\s)\s+", ""),
    # Analyser model suffixes: "модель: х-3", "(bs-200)"
    (r"\s*/?\s*модель\s*:\s*[\w\-]+\s*", " "),
    (r"\s*\((?:bs|ba|mindray|cobas|abbott|roche|siemens|architect)[\w\-\s]*\)", " "),
    # Trailing lab-order code lists: "(лд 001, 002, 004)"
    (r"\s*\((?:[а-яa-z]{1,4}\s?\d{2,4}[,\s]*){2,}\)", " "),
    # Pure decoration
    (r"\s*\.\s*$", ""),
    (r'\s*["“”«»]\s*$', ""),
    (r"\s{2,}", " "),
]
_NOISE_COMPILED = [(re.compile(p, re.UNICODE), r) for p, r in _NOISE_RULES]


def strip_catalogue_noise(text: str) -> str:
    """Remove clinic-internal catalogue codes and analyser model identifiers.

    These vary between clinics for the *same* service, so they inflate the
    unique-service count without carrying medical meaning.

    Examples
    --------
    >>> strip_catalogue_noise("ал-004-ж e80 - эпителий козы")
    'e80 - эпителий козы'
    >>> strip_catalogue_noise("онкомаркер (ca-242) ихла / модель: х-3")
    'онкомаркер (ca-242) ихла'
    """
    for rx, repl in _NOISE_COMPILED:
        text = rx.sub(repl, text)
    return text.strip(" -–—.,")


# --------------------------------------------------------------------------- #
# 4. Full canonicalisation
# --------------------------------------------------------------------------- #


def canonicalize(value: object) -> str | None:
    """Full normalization chain: format -> homoglyph -> noise -> abbreviation.

    Examples
    --------
    >>> canonicalize("  УЗД  щитовидной железы ")
    'узи щитовидной железы'
    >>> canonicalize("МРТ головного мозга с контрастом") !=canonicalize("МРТ головного мозга")
    True
    """
    text = normalize_service_text(value)
    if text is None:
        return None
    text = fix_homoglyphs(text)
    text = strip_catalogue_noise(text)
    text = apply_abbreviations(text)
    text = re.sub(r"\s{2,}", " ", text).strip(" -–—.,")
    return text or None


def canonicalize_series(series: pd.Series) -> pd.Series:
    return series.map(canonicalize).astype("string")


# --------------------------------------------------------------------------- #
# 5. Medical attribute extraction
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AttributeRule:
    name: str
    pattern: str


#: Clinically meaningful modifiers that must never be normalized away, and that
#: a model benefits from seeing as explicit features.
ATTRIBUTE_RULES: tuple[AttributeRule, ...] = (
    AttributeRule("attr_contrast", r"контраст|contrast"),
    AttributeRule("attr_anesthesia", r"наркоз|анестез|седаци"),
    AttributeRule("attr_child", r"детск|для\s+детей|ребен|педиатр|бол[аи]lar"),
    AttributeRule("attr_repeat_visit", r"повторн"),
    AttributeRule("attr_primary_visit", r"первичн"),
    AttributeRule("attr_bilateral", r"двухсторон|двусторон|обе\s|билатер|2\s*сторон"),
    AttributeRule("attr_unilateral", r"односторон|одной\s|унилатер"),
    AttributeRule("attr_package", r"панель|комплекс|check-?up|чек-?ап|скрининг|программа|пакет"),
    AttributeRule("attr_urgent", r"cito|срочн|экспресс"),
    AttributeRule("attr_surgery", r"операц|хирург|резекц|эктоми|пластик|лапароскоп|ампутац"),
    AttributeRule("attr_laparoscopic", r"лапароскоп"),
    AttributeRule("attr_consultation", r"консультация"),
    AttributeRule("attr_quantitative", r"количествен|титр"),
    AttributeRule("attr_home_visit", r"на\s+дому|выезд|выход\s+"),
)

_CATEGORY_NUM = re.compile(r"(\d+)\s*категория")
_DURATION_MIN = re.compile(r"(\d{1,3})\s*мин")
_AGE_RANGE = re.compile(r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s*(?:год|лет|года|мес)")
_QUANTITY = re.compile(r"(\d{1,3})\s*(?:шт|сеанс|процедур)")


def extract_attributes(canonical: pd.Series) -> pd.DataFrame:
    """Extract explicit medical-modifier features from canonical service text.

    Returns boolean flags plus a few ordinal attributes (complexity category,
    duration in minutes, age-range bounds, quantity). ``NaN`` means "not stated
    in the name", which is itself informative and is preserved rather than
    imputed.
    """
    s = canonical.fillna("")
    out = pd.DataFrame(index=canonical.index)

    for rule in ATTRIBUTE_RULES:
        out[rule.name] = s.str.contains(rule.pattern, regex=True, na=False)

    out["attr_category_num"] = pd.to_numeric(
        s.str.extract(_CATEGORY_NUM, expand=False), errors="coerce")
    out["attr_duration_min"] = pd.to_numeric(
        s.str.extract(_DURATION_MIN, expand=False), errors="coerce")
    ages = s.str.extract(_AGE_RANGE)
    out["attr_age_from"] = pd.to_numeric(ages[0], errors="coerce")
    out["attr_age_to"] = pd.to_numeric(ages[1], errors="coerce")
    out["attr_quantity"] = pd.to_numeric(
        s.str.extract(_QUANTITY, expand=False), errors="coerce")

    out["attr_n_tokens"] = s.str.split().str.len().astype("float")
    out["attr_n_chars"] = s.str.len().astype("float")
    out["attr_has_parens"] = s.str.contains(r"\(", regex=True, na=False)
    out["attr_has_digits"] = s.str.contains(r"\d", regex=True, na=False)
    out["attr_is_latin"] = s.str.count(r"[a-z]") > s.str.count(r"[а-я]")

    return out


# --------------------------------------------------------------------------- #
# 6. Service family (hierarchical fallback level)
# --------------------------------------------------------------------------- #

#: Modality keywords checked in order; the first hit names the family prefix.
_MODALITIES: tuple[tuple[str, str], ...] = (
    ("мскт", r"^мскт\b|\bмскт\b"),
    ("мрт", r"^мрт\b|\bмрт\b"),
    ("кт", r"^кт\b|\bкт\b"),
    ("узи", r"^узи\b|\bузи\b|допплер|доплер|эхограф"),
    ("рентген", r"рентген|флюорограф"),
    ("эндоскопия", r"скопия|эндоскоп|гастроскоп|колоноскоп|бронхоскоп"),
    ("функц_диагностика", r"^экг\b|^ээг\b|эхокардиограф|спирограф|холтер|реограф"),
    ("лаборатория", r"^оак$|^оам$|антитела|^ig\b|\big\s|pcr|ифа|бакпосев|биохимия|"
                    r"аллерген|онкомаркер|гормон|витамин|днк|мазок|цитолог|гистолог"),
    ("консультация", r"консультация"),
    ("массаж", r"массаж|мануальн"),
    ("физиотерапия", r"физиотерап|лазер|магнитотерап|электрофорез|ингаляц|узт\b"),
    ("хирургия", r"операц|хирург|резекц|эктоми|пластик|лапароскоп|удаление|"
                 r"иссечение|вправление|ампутац"),
    ("стоматология", r"кариес|пломб|зуб|имплант\w*\s*зуб|коронк|протез"),
    ("процедура", r"инъекц|укол|капельниц|перевязк|катетер|пункц|блокад"),
)
_MODALITIES_COMPILED = [(n, re.compile(p, re.UNICODE)) for n, p in _MODALITIES]

_STOPWORDS = {
    "и", "в", "на", "с", "по", "для", "без", "к", "при", "из", "от", "до",
    "или", "у", "а", "the", "of", "for", "with",
}


def _head_token(text: str, exclude: str | None = None) -> str:
    """First content-bearing token, used as the family's specificity suffix.

    ``exclude`` drops the modality word itself so that families read
    ``узи/щитовидной`` rather than the degenerate ``узи/узи``.
    """
    skip = set(_STOPWORDS)
    if exclude:
        skip.add(exclude)
        skip.update(exclude.split("_"))
    for tok in re.findall(r"[^\W\d_]+", text):
        if len(tok) > 2 and tok not in skip:
            return tok
    return "общее"


def assign_family(canonical: object, category: object = None) -> str:
    """Assign a coarse service family for hierarchical fallback.

    The family is ``<modality>/<head token>`` when a modality is recognised,
    otherwise ``<category>/<head token>``. This is intentionally lossy: it
    exists to give sparse services a statistically populated parent, not to
    assert clinical equivalence.

    Examples
    --------
    >>> assign_family("мрт головного мозга с контрастом")
    'мрт/головного'
    >>> assign_family("узи щитовидной железы")
    'узи/щитовидной'
    """
    if canonical is None or (isinstance(canonical, float) and pd.isna(canonical)):
        return "unknown/unknown"
    text = str(canonical)
    for name, rx in _MODALITIES_COMPILED:
        if rx.search(text):
            return f"{name}/{_head_token(text, exclude=name)}"
    cat = "прочее" if category is None or pd.isna(category) else str(category).lower()
    return f"{cat}/{_head_token(text)}"


def assign_family_series(canonical: pd.Series, category: pd.Series) -> pd.Series:
    return pd.Series(
        [assign_family(c, k) for c, k in zip(canonical, category)],
        index=canonical.index, dtype="string",
    )
