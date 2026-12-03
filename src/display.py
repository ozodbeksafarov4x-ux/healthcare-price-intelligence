"""Human-readable service labels in Uzbek, Russian and English.

Why this module exists
----------------------
``service_canonical`` is a **matching key, not a label**. The normalization step
deliberately rewrites names to make them comparable — it folds
``Общий анализ крови`` to ``оак`` and ``Общий анализ мочи`` to ``оам``, which is
correct for matching and terrible for a user, who sees an opaque acronym and
cannot search for it either. Showing the canonical form in the interface was a
design error; the interface shows a label produced here, and the model keeps
using the canonical key underneath.

How the translation is done
---------------------------
Not by machine translation. Imaging names in this dataset are overwhelmingly
compositional — ``<modality> <anatomy>``, e.g. ``узи щитовидной железы`` — so a
curated vocabulary of ~40 modalities and ~70 anatomical phrases covers several
thousand distinct services *exactly*, with no risk of inventing medical
terminology. Laboratory analytes are handled by a curated term list, because
most are Latin-derived and translate one-to-one.

Anything the vocabulary does not cover keeps its **published Russian name**.
That is the honest fallback: it is what the clinic actually lists, and a wrong
Uzbek guess would be worse than a correct Russian one. The published original is
always shown alongside the label, so nothing is hidden.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #

#: Leading modality token -> (uz, en). Russian keeps the source wording.
MODALITY: dict[str, tuple[str, str]] = {
    "узи": ("UZI", "Ultrasound"),
    "мрт": ("MRT", "MRI"),
    "мскт": ("MSKT", "CT scan"),
    "кт": ("KT", "CT"),
    "рентгенография": ("Rentgen", "X-ray"),
    "рентген": ("Rentgen", "X-ray"),
    "маммография": ("Mammografiya", "Mammography"),
    "допплерография": ("Dopplerografiya", "Doppler"),
    "допплер": ("Doppler", "Doppler"),
    "доплер": ("Doppler", "Doppler"),
    "эхокардиография": ("Exokardiografiya", "Echocardiography"),
    "нейросонография": ("Neyrosonografiya", "Neurosonography"),
    "консультация": ("Konsultatsiya", "Consultation"),
    "массаж": ("Massaj", "Massage"),
    "удаление": ("Olib tashlash", "Removal"),
    "биопсия": ("Biopsiya", "Biopsy"),
    "пункция": ("Punksiya", "Puncture"),
    "бакпосев": ("Bakposev", "Bacterial culture"),
    "антитела": ("Antitelalar", "Antibodies"),
    "аллерген": ("Allergen", "Allergen"),
    "спермограмма": ("Spermogramma", "Semen analysis"),
    "эпиляция": ("Epilyatsiya", "Hair removal"),
}

#: Anatomical / regional phrases, longest first at match time.
ANATOMY: dict[str, tuple[str, str]] = {
    "щитовидной железы": ("qalqonsimon bez", "thyroid"),
    "поджелудочной железы": ("me'da osti bezi", "pancreas"),
    "молочных желез": ("sut bezlari", "breast"),
    "печени и желчного пузыря": ("jigar va o't pufagi", "liver and gallbladder"),
    "плевральной полости": ("plevra bo'shlig'i", "pleural cavity"),
    "брюшной полости": ("qorin bo'shlig'i", "abdomen"),
    "органов малого таза": ("kichik tos a'zolari", "pelvic organs"),
    "мягких тканей шеи": ("bo'yin yumshoq to'qimalari", "neck soft tissue"),
    "мягких тканей": ("yumshoq to'qimalar", "soft tissue"),
    "шейного отдела позвоночника": ("bo'yin umurtqasi", "cervical spine"),
    "грудного отдела позвоночника": ("ko'krak umurtqasi", "thoracic spine"),
    "пояснично-крестцового отдела позвоночника":
        ("bel-dumg'aza umurtqasi", "lumbosacral spine"),
    "тазобедренных суставов": ("chanoq-son bo'g'imlari", "hip joints"),
    "коленного сустава": ("tizza bo'g'imi", "knee joint"),
    "придаточных пазух носа": ("burun yon bo'shliqlari", "paranasal sinuses"),
    "височных костей": ("chakka suyaklari", "temporal bones"),
    "грудной клетки": ("ko'krak qafasi", "chest"),
    "головного мозга": ("bosh miya", "brain"),
    "костей таза": ("tos suyaklari", "pelvic bones"),
    "мочевого пузыря": ("siydik pufagi", "bladder"),
    "предстательной железы": ("prostata bezi", "prostate"),
    "надпочечников": ("buyrak usti bezlari", "adrenal glands"),
    "лимфоузлов": ("limfa tugunlari", "lymph nodes"),
    "селезенки": ("taloq", "spleen"),
    "почек": ("buyraklar", "kidneys"),
    "печени": ("jigar", "liver"),
    "сердца": ("yurak", "heart"),
    "гипофиза": ("gipofiz", "pituitary"),
    "черепа": ("bosh suyagi", "skull"),
    "ключицы": ("o'mrov suyagi", "clavicle"),
    "плода": ("homila", "fetus"),
    "матки": ("bachadon", "uterus"),
    "простаты": ("prostata", "prostate"),
    "суставов": ("bo'g'imlar", "joints"),
    "сосудов": ("qon tomirlar", "vessels"),
    "позвоночника": ("umurtqa", "spine"),
    "легких": ("o'pka", "lungs"),
    "глаза": ("ko'z", "eye"),
    "зуба": ("tish", "tooth"),
    # Specimen nouns. These behave exactly like anatomy in a service name
    # ("бакпосев мочи", "анализ крови"), so they live in the same table.
    "крови": ("qon", "blood"),
    "кровь": ("qon", "blood"),
    "мочи": ("siydik", "urine"),
    "моча": ("siydik", "urine"),
    "кала": ("najas", "stool"),
    "мокроты": ("balg'am", "sputum"),
    "слюны": ("so'lak", "saliva"),
    "спинномозговой жидкости": ("orqa miya suyuqligi",
                                "cerebrospinal fluid"),
}

#: Laboratory analytes and standalone services.
LAB: dict[str, tuple[str, str]] = {
    "оак": ("Umumiy qon tahlili", "Complete blood count"),
    "оам": ("Umumiy siydik tahlili", "Urinalysis"),
    "общий белок": ("Umumiy oqsil", "Total protein"),
    "мочевина": ("Mochevina", "Urea"),
    "мочевая кислота": ("Siydik kislotasi", "Uric acid"),
    "щелочная фосфатаза": ("Ishqoriy fosfataza", "Alkaline phosphatase"),
    "холестерин общий": ("Umumiy xolesterin", "Total cholesterol"),
    "холестерин": ("Xolesterin", "Cholesterol"),
    "железо": ("Temir", "Iron"),
    "магний": ("Magniy", "Magnesium"),
    "калий": ("Kaliy", "Potassium"),
    "натрий": ("Natriy", "Sodium"),
    "фосфор": ("Fosfor", "Phosphorus"),
    "хлор": ("Xlor", "Chloride"),
    "цинк": ("Rux", "Zinc"),
    "кальций": ("Kalsiy", "Calcium"),
    "глюкоза": ("Glyukoza", "Glucose"),
    "фибриноген": ("Fibrinogen", "Fibrinogen"),
    "триглицериды": ("Triglitseridlar", "Triglycerides"),
    "ферритин": ("Ferritin", "Ferritin"),
    "пролактин": ("Prolaktin", "Prolactin"),
    "альбумин": ("Albumin", "Albumin"),
    "инсулин": ("Insulin", "Insulin"),
    "кортизол": ("Kortizol", "Cortisol"),
    "прогестерон": ("Progesteron", "Progesterone"),
    "тестостерон": ("Testosteron", "Testosterone"),
    "эстрадиол": ("Estradiol", "Estradiol"),
    "креатинин": ("Kreatinin", "Creatinine"),
    "гомоцистеин": ("Gomotsistein", "Homocysteine"),
    "кальцитонин": ("Kaltsitonin", "Calcitonin"),
    "ренин": ("Renin", "Renin"),
    "альдостерон": ("Aldosteron", "Aldosterone"),
    "прокальцитонин": ("Prokaltsitonin", "Procalcitonin"),
    "липаза": ("Lipaza", "Lipase"),
    "тимоловая проба": ("Timol sinovi", "Thymol turbidity test"),
    "с-пептид": ("S-peptid", "C-peptide"),
    "мно": ("MNO", "INR"),
    "тромбиновое время": ("Trombin vaqti", "Thrombin time"),
    "спермограмма": ("Spermogramma", "Semen analysis"),
    "коагулограмма": ("Koagulogramma", "Coagulation panel"),
    "группа крови": ("Qon guruhi", "Blood group"),
    # Standard clinical acronyms. Each of these has a settled international
    # form, so mapping them is transcription, not translation — and leaving
    # them in Cyrillic makes an otherwise-translated label unreadable.
    "экг": ("EKG", "ECG"),
    "ээг": ("EEG", "EEG"),
    "эхокг": ("ExoKG", "Echocardiogram"),
    "уздг": ("UZDG", "Doppler ultrasound"),
    "пса": ("PSA", "PSA"),
    "ттг": ("TTG", "TSH"),
    "алт": ("ALT", "ALT"),
    "аст": ("AST", "AST"),
    "ггт": ("GGT", "GGT"),
    "лдг": ("LDG", "LDH"),
    "кфк": ("KFK", "CPK"),
    "соэ": ("EChT", "ESR"),
    "срб": ("SRB", "CRP"),
    "хгч": ("XGCh", "hCG"),
    "лг": ("LG", "LH"),
    "фсг": ("FSG", "FSH"),
    "актг": ("AKTG", "ACTH"),
    "вич": ("OIV", "HIV"),
    "пти": ("PTI", "Prothrombin index"),
    "ачтв": ("AChTV", "APTT"),
    "лпнп": ("LPNP", "LDL cholesterol"),
    "лпвп": ("LPVP", "HDL cholesterol"),
    "лпонп": ("LPONP", "VLDL cholesterol"),
    "рф": ("RF", "Rheumatoid factor"),
    "цик": ("SIK", "Circulating immune complexes"),
}

#: Prepositional phrases naming the specimen a measurement is made in. Longer
#: than the bare specimen noun, so they win the longest-match race and produce
#: "Glucose in blood" rather than "Glucose в blood".
CONTEXT: dict[str, tuple[str, str]] = {
    "в крови": ("qonda", "in blood"),
    "в моче": ("siydikda", "in urine"),
    "в сыворотке": ("zardobda", "in serum"),
    "в кале": ("najasda", "in stool"),
    "в слюне": ("so'lakda", "in saliva"),
    "натощак": ("och qoringa", "fasting"),
}

#: Infectious agents. Every name here is international nomenclature — the
#: organism is called the same thing in every language, in Latin script — so
#: this is transcription, not translation. Chosen by measuring which leading
#: words actually blocked a label, weighted by listings, rather than guessed.
PATHOGEN: dict[str, tuple[str, str]] = {
    "вирус": ("Virus", "Virus"),
    "гепатит": ("Gepatit", "Hepatitis"),
    "цитомегаловирус": ("Sitomegalovirus", "Cytomegalovirus"),
    "cytomegalovirus": ("Sitomegalovirus", "Cytomegalovirus"),
    "герпес": ("Gerpes", "Herpes"),
    "herpes": ("Gerpes", "Herpes"),
    "впч": ("HPV", "HPV"),
    "микоплазма": ("Mikoplazma", "Mycoplasma"),
    "mycoplasma": ("Mikoplazma", "Mycoplasma"),
    "уреаплазма": ("Ureaplazma", "Ureaplasma"),
    "ureaplasma": ("Ureaplazma", "Ureaplasma"),
    "хламидия": ("Xlamidiya", "Chlamydia"),
    "хламидии": ("Xlamidiya", "Chlamydia"),
    "chlamydia": ("Xlamidiya", "Chlamydia"),
    "токсоплазма": ("Toksoplazma", "Toxoplasma"),
    "toxoplasma": ("Toksoplazma", "Toxoplasma"),
    "бруцеллез": ("Brutsellyoz", "Brucellosis"),
    "туберкулез": ("Sil", "Tuberculosis"),
    "лямблии": ("Lyamblioz", "Giardia"),
    "хеликобактер": ("Xelikobakter", "Helicobacter"),
    "helicobacter": ("Xelikobakter", "Helicobacter"),
    "кандида": ("Kandida", "Candida"),
    "candida": ("Kandida", "Candida"),
    "краснуха": ("Qizilcha", "Rubella"),
    "rubella": ("Qizilcha", "Rubella"),
    "сифилис": ("Zaxm", "Syphilis"),
    "hcv": ("HCV", "HCV"),
    "hbsag": ("HBsAg", "HBsAg"),
    "hbs": ("HBs", "HBs"),
}

#: Additional analytes and laboratory head-words, same measured origin.
ANALYTE: dict[str, tuple[str, str]] = {
    "витамин": ("Vitamin", "Vitamin"),
    "билирубин": ("Bilirubin", "Bilirubin"),
    "альфа-амилаза": ("Alfa-amilaza", "Alpha-amylase"),
    "амилаза": ("Amilaza", "Amylase"),
    "интерлейкин": ("Interleykin", "Interleukin"),
    "тироксин": ("Tiroksin", "Thyroxine"),
    "трийодтиронин": ("Triyodtironin", "Triiodothyronine"),
    "тиреоглобулин": ("Tireoglobulin", "Thyroglobulin"),
    "тропонин": ("Troponin", "Troponin"),
    "глобулин": ("Globulin", "Globulin"),
    "иммуноглобулин": ("Immunoglobulin", "Immunoglobulin"),
    "с-реактивный белок": ("S-reaktiv oqsil", "C-reactive protein"),
    "с-реактивный": ("S-reaktiv", "C-reactive"),
    "ревматоидный фактор": ("Revmatoid omil", "Rheumatoid factor"),
    "ревматоидный": ("Revmatoid", "Rheumatoid"),
    "волчаночный антикоагулянт": ("Lupus antikoagulyanti",
                                  "Lupus anticoagulant"),
    "волчаночный": ("Lupus", "Lupus"),
    "антиген": ("Antigen", "Antigen"),
    "антитело": ("Antitelo", "Antibody"),
    "белок": ("Oqsil", "Protein"),
    "медь": ("Mis", "Copper"),
    "проба": ("Sinov", "Test"),
    "индекс": ("Indeks", "Index"),
    "скрининг": ("Skrining", "Screening"),
    "панель": ("Panel", "Panel"),
    "аллергопанель": ("Allergopanel", "Allergy panel"),
    "аллергены": ("Allergenlar", "Allergens"),
    "allergen": ("Allergen", "Allergen"),
    "immunocap": ("ImmunoCAP", "ImmunoCAP"),
    "днк": ("DNK", "DNA"),
    "рнк": ("RNK", "RNA"),
    "пцр": ("PSR", "PCR"),
    "pcr": ("PSR", "PCR"),
    "ифа": ("IFA", "ELISA"),
    "ig": ("Ig", "Ig"),
    "anti": ("Anti", "Anti"),
    "са": ("CA", "CA"),
    "мазок": ("Surtma", "Smear"),
    "кал": ("Najas", "Stool"),
    "бак": ("Bakteriologik", "Bacteriological"),
    "гистологическое": ("Gistologik", "Histological"),
    "гистология": ("Gistologiya", "Histology"),
    "цитология": ("Sitologiya", "Cytology"),
    "цитологическое": ("Sitologik", "Cytological"),
    "фолликулометрия": ("Follikulometriya", "Folliculometry"),
    "углеводный": ("Uglevodli", "Carbohydrate"),
    "свободный": ("Erkin", "Free"),
    "свободная": ("Erkin", "Free"),
    "свободные": ("Erkin", "Free"),
    "комплексное": ("Kompleks", "Comprehensive"),
    "комплексный": ("Kompleks", "Comprehensive"),
}

#: Procedure head-words.
PROCEDURE: dict[str, tuple[str, str]] = {
    "лечение": ("Davolash", "Treatment"),
    "лазерная": ("Lazer", "Laser"),
    "лазерное": ("Lazer", "Laser"),
    "лазерный": ("Lazer", "Laser"),
    "лапароскопическая": ("Laparoskopik", "Laparoscopic"),
    "лапароскопия": ("Laparoskopiya", "Laparoscopy"),
    "пластика": ("Plastika", "Plasty"),
    "промывание": ("Yuvish", "Irrigation"),
    "вскрытие": ("Ochish", "Drainage"),
    "обработка": ("Ishlov berish", "Wound care"),
    "операция": ("Operatsiya", "Surgery"),
    "установка": ("O'rnatish", "Placement"),
    "снятие": ("Olib tashlash", "Removal"),
    "иссечение": ("Kesib olish", "Excision"),
    "дренирование": ("Drenajlash", "Drainage"),
    "физиотерапия": ("Fizioterapiya", "Physiotherapy"),
}


#: Medical specialists, in the genitive form consultations use
#: ("консультация кардиолога"). Merged into the anatomy lookup because the
#: matching mechanism is identical — a trailing noun phrase after a modality.
SPECIALIST: dict[str, tuple[str, str]] = {
    "кардиолога": ("kardiolog", "cardiologist"),
    "невролога": ("nevrolog", "neurologist"),
    "невропатолога": ("nevropatolog", "neurologist"),
    "эндокринолога": ("endokrinolog", "endocrinologist"),
    "гастроэнтеролога": ("gastroenterolog", "gastroenterologist"),
    "гинеколога": ("ginekolog", "gynaecologist"),
    "уролога": ("urolog", "urologist"),
    "офтальмолога": ("oftalmolog", "ophthalmologist"),
    "окулиста": ("okulist", "ophthalmologist"),
    "лор": ("LOR", "ENT"),
    "отоларинголога": ("otolaringolog", "ENT specialist"),
    "дерматолога": ("dermatolog", "dermatologist"),
    "терапевта": ("terapevt", "physician"),
    "педиатра": ("pediatr", "paediatrician"),
    "хирурга": ("jarroh", "surgeon"),
    "травматолога": ("travmatolog", "traumatologist"),
    "ортопеда": ("ortoped", "orthopaedist"),
    "онколога": ("onkolog", "oncologist"),
    "нефролога": ("nefrolog", "nephrologist"),
    "пульмонолога": ("pulmonolog", "pulmonologist"),
    "ревматолога": ("revmatolog", "rheumatologist"),
    "аллерголога": ("allergolog", "allergist"),
    "психиатра": ("psixiatr", "psychiatrist"),
    "психолога": ("psixolog", "psychologist"),
    "стоматолога": ("stomatolog", "dentist"),
    "маммолога": ("mammolog", "mammologist"),
    "проктолога": ("proktolog", "proctologist"),
    "инфекциониста": ("infeksionist", "infectious disease specialist"),
    "гематолога": ("gematolog", "haematologist"),
    "физиотерапевта": ("fizioterapevt", "physiotherapist"),
}

#: Generic service head-words. These open a service name but, unlike the
#: entries in :data:`MODALITY`, do not imply a ``<head> — <object>`` reading;
#: they are translated in place by the general pass below.
ACTION: dict[str, tuple[str, str]] = {
    "анализ": ("Tahlil", "Test"),
    "анализы": ("Tahlillar", "Tests"),
    "исследование": ("Tekshiruv", "Investigation"),
    "определение": ("Aniqlash", "Measurement"),
    "осмотр": ("Ko'rik", "Examination"),
    "прием": ("Qabul", "Visit"),
    "приём": ("Qabul", "Visit"),
    "забор": ("Namuna olish", "Sample collection"),
    "профиль": ("Profil", "Panel"),
    "комплекс": ("Majmua", "Package"),
    "обследование": ("Tekshiruv", "Check-up"),
    "процедура": ("Muolaja", "Procedure"),
    "перевязка": ("Bog'lash", "Dressing change"),
    "инъекция": ("In'yeksiya", "Injection"),
    "капельница": ("Tomchi", "IV drip"),
    "вакцинация": ("Emlash", "Vaccination"),
    "прививка": ("Emlash", "Vaccination"),
}

#: Trailing qualifiers worth translating when they appear.
QUALIFIER: dict[str, tuple[str, str]] = {
    "с контрастом": ("kontrast bilan", "with contrast"),
    "без контраста": ("kontrastsiz", "without contrast"),
    "с допплером": ("doppler bilan", "with Doppler"),
    "с допплерографией": ("dopplerografiya bilan", "with Doppler"),
    "трансвагинально": ("transvaginal", "transvaginal"),
    "первичный": ("birlamchi", "initial"),
    "повторный": ("takroriy", "repeat"),
    "детский": ("bolalar uchun", "paediatric"),
    "общий": ("umumiy", "general"),
}

_LANG_IDX = {"uz": 0, "en": 1}

#: Specialists appear both in the genitive ("консультация кардиолога") and the
#: nominative ("кардиолог"). Deriving the nominative by dropping the genitive
#: ending keeps one hand-written table instead of two that can drift apart.
_SPECIALIST_NOM: dict[str, tuple[str, str]] = {}
for _gen, _pair in SPECIALIST.items():
    if _gen.endswith("а") and len(_gen) > 4:
        _SPECIALIST_NOM.setdefault(_gen[:-1], (_pair[0].capitalize(), _pair[1]))

_NOUNS: dict[str, tuple[str, str]] = {**ANATOMY, **SPECIALIST}
_ANATOMY_KEYS = sorted(_NOUNS, key=len, reverse=True)
_QUALIFIER_KEYS = sorted(QUALIFIER, key=len, reverse=True)

#: Everything the general pass can translate, longest key first so
#: "щитовидной железы" wins over "железы".
_ALL: dict[str, tuple[str, str]] = {
    **ANATOMY, **SPECIALIST, **_SPECIALIST_NOM, **ANALYTE, **PATHOGEN,
    **PROCEDURE, **LAB, **QUALIFIER, **ACTION, **CONTEXT, **MODALITY,
}
_ALL_KEYS = sorted(_ALL, key=len, reverse=True)
_WORD_START = re.compile(r"\w", re.UNICODE)


def _case_fold(value: str) -> str:
    """Lower-case a vocabulary entry for use inside a phrase.

    Entries are written in their standalone form ("Konsultatsiya", "Umumiy qon
    tahlili"), which reads wrong mid-label. Acronyms are left alone: "MRT" and
    "CT scan" must keep their capitals.
    """
    head = value.split(" ", 1)[0]
    # Two or more capitals in the first word means an acronym ("MRT", "CT",
    # "EChT"), not a capitalised ordinary word ("Konsultatsiya").
    if sum(c.isupper() for c in head) >= 2 or not value[:1].isupper():
        return value
    return value[0].lower() + value[1:]


#: Cyrillic type-letters that name a variant rather than spell a word:
#: "гепатит в" is hepatitis **B**, "витамин д" is vitamin **D**, "ig е" is
#: IgE. Left alone they make a translated label look half-finished.
_TYPE_LETTER = {"а": "A", "в": "B", "с": "C", "д": "D", "е": "E", "ё": "E",
                "г": "G", "к": "K", "м": "M", "о": "O", "р": "P", "т": "T",
                "х": "X", "у": "Y"}


def _fix_lone_letters(text: str) -> str:
    """Upper-case standalone letters and map Cyrillic type-letters to Latin.

    Only a letter that is **not** followed by another word is touched, because
    a lone Cyrillic letter before a word is far more likely to be a preposition
    ("анализ с нагрузкой") than a variant name.
    """
    parts = re.split(r"(\W+)", text)
    for i, tok in enumerate(parts):
        if len(tok) != 1 or not tok.isalpha():
            continue
        nxt = next((p for p in parts[i + 1:] if p.strip()), "")
        if nxt[:1].isalpha():
            continue
        parts[i] = _TYPE_LETTER.get(tok.lower(), tok).upper()
    return "".join(parts)


def _drop_echo(label: str) -> str:
    """Collapse a phrase that translation caused to repeat itself.

    ``Общий анализ крови (ОАК)`` normalises to ``оак (оак)`` — both halves are
    the same term, and translating each independently yields "Complete blood
    count (Complete blood count)". The repetition is an artefact of the source
    naming its own acronym, so it is removed rather than shown.
    """
    m = re.match(r"^(.*?)\s*\((.*?)\)(.*)$", label)
    if m and m.group(1).strip().lower() == m.group(2).strip().lower():
        return (m.group(1) + m.group(3)).strip()
    m = re.match(r"^(.*?)\s*[.,]\s*(.*)$", label)
    if m and m.group(1).strip().lower() == m.group(2).strip().lower():
        return m.group(1).strip()
    return label


def _lookup(table: dict[str, tuple[str, str]], key: str, lang: str) -> str | None:
    entry = table.get(key)
    if entry is None:
        return None
    return entry[_LANG_IDX[lang]]


def _walk(text: str, lang: str) -> str | None:
    """Left-to-right longest-match translation over the curated vocabulary.

    Every recognised phrase is replaced; everything else is copied verbatim, so
    the pass can never invent terminology — the worst case is a label that is
    partly still Russian, which is exactly what the published name would have
    been anyway.

    Returns ``None`` unless the **leading** phrase was translated. That single
    condition is what keeps the output readable: "Ko'rik kardiolog" reads as a
    label in the target language, while "Первичный kardiolog" reads as a bug.
    """
    i, n = 0, len(text)
    parts: list[str] = []
    first_content_matched: bool | None = None
    hits = 0

    while i < n:
        ch = text[i]
        if not ch.isalnum():
            parts.append(ch)
            i += 1
            continue

        hit = None
        for key in _ALL_KEYS:
            if not text.startswith(key, i):
                continue
            end = i + len(key)
            if end < n and _WORD_START.match(text[end]):
                continue  # matched only a prefix of a longer word
            hit = key
            break

        if hit is not None:
            value = _ALL[hit][_LANG_IDX[lang]]
            parts.append(value if first_content_matched is None
                         else _case_fold(value))
            hits += 1
            i += len(hit)
            if first_content_matched is None:
                first_content_matched = True
        else:
            j = i
            while j < n and text[j].isalnum():
                j += 1
            parts.append(text[i:j])
            i = j
            if first_content_matched is None:
                first_content_matched = False

    if not hits or not first_content_matched:
        return None
    out = _drop_echo("".join(parts).strip(" -—:,"))
    out = _fix_lone_letters(re.sub(r"\s{2,}", " ", out))
    return out[:1].upper() + out[1:] if out else None


def display_name(canonical: str, original: str | None = None,
                 lang: str = "ru") -> str:
    """Human-readable label for a service in the requested language.

    Russian returns the **published** name (``original``), because that is what
    the clinic actually wrote — the canonical form is a normalised key, not
    something to show anyone.

    Uzbek and English are built compositionally from curated vocabulary. If the
    vocabulary cannot account for the name, the published Russian name is
    returned unchanged rather than partially or speculatively translated.

    Examples
    --------
    >>> display_name("узи щитовидной железы", "УЗИ щитовидной железы", "en")
    'Ultrasound — thyroid'
    >>> display_name("оак", "Общий анализ крови", "uz")
    'Umumiy qon tahlili'
    >>> display_name("оак", "Общий анализ крови", "ru")
    'Общий анализ крови'
    >>> display_name("нечто неизвестное", "Нечто неизвестное", "en")
    'Нечто неизвестное'
    """
    published = (original or canonical or "").strip()
    if lang == "ru" or not canonical:
        return published or canonical

    text = canonical.strip().lower()

    # 1. Whole-name laboratory / standalone match.
    hit = _lookup(LAB, text, lang)
    if hit:
        return hit

    # 2. Compositional: <modality> <anatomy> [qualifier].
    for mod, labels in MODALITY.items():
        if not text.startswith(mod + " ") and text != mod:
            continue
        rest = text[len(mod):].strip(" -—:")
        mod_label = labels[_LANG_IDX[lang]]
        if not rest:
            return mod_label

        quals: list[str] = []
        for q in _QUALIFIER_KEYS:
            if q in rest:
                quals.append(_lookup(QUALIFIER, q, lang) or q)
                rest = rest.replace(q, " ").strip(" ,()-")

        for key in _ANATOMY_KEYS:
            if rest.startswith(key) or rest == key:
                label = f"{mod_label} — {_lookup(_NOUNS, key, lang)}"
                leftover = rest[len(key):].strip(" ,()-+")
                if quals:
                    label += f" ({', '.join(quals)})"
                if leftover:
                    # Untranslated remainder is kept verbatim rather than
                    # dropped, so the label never silently loses meaning.
                    label += f" · {leftover}"
                return label

        # Modality known, anatomy not in the vocabulary. Translating the part
        # we are sure of and leaving the rest in the published Russian beats
        # both guessing and giving up: "Ultrasound — плевральной полости" is
        # immediately more useful to a non-Russian reader than the bare
        # Russian, and invents nothing.
        rest_label = f"{mod_label} — {rest}" if rest else mod_label
        if quals:
            rest_label += f" ({', '.join(quals)})"
        return rest_label

    # 3. General pass: translate every phrase the vocabulary recognises and
    #    leave the rest verbatim.
    walked = _walk(text, lang)
    if walked:
        return walked

    # 4. Nothing reliable to say — keep the published name.
    return published or canonical


def bilingual(canonical: str, original: str | None, lang: str) -> tuple[str, str]:
    """Return ``(label, secondary)``; secondary is empty when they coincide."""
    label = display_name(canonical, original, lang)
    published = (original or canonical or "").strip()
    return label, ("" if label.strip() == published else published)
