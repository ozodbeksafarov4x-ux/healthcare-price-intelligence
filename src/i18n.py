"""Interface translations and cross-language service search.

Two separate problems, deliberately solved differently.

**Interface text** is fully translated into Uzbek, Russian and English. It is a
closed set of ~60 strings, so translation is exact and complete.

**Service names are not translated.** The source price lists are published in
Russian (with some Latin laboratory nomenclature), and there are 42,123 distinct
service names. Machine-translating them would introduce errors into medical
terminology — exactly the kind of silent corruption the rest of this project
works to avoid — and would show users a name no clinic actually publishes.

Instead, search is made *multilingual at the query end*: an English or Uzbek
query is expanded into its Russian equivalents before matching, so typing
``mri brain`` or ``bosh miya`` finds ``МРТ головного мозга``. Results are
displayed in the source language, which is what the clinic actually lists.

The alias table below was built from the **actual token frequencies** in the
dataset (the 70 most common tokens across 76,673 listings), not from a generic
medical glossary — so it covers what users will really type rather than what a
textbook contains.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------- #
# Interface strings
# --------------------------------------------------------------------------- #

LANGUAGES = {"uz": "O'zbekcha", "ru": "Русский", "en": "English"}
DEFAULT_LANG = "ru"

UI: dict[str, dict[str, str]] = {
    "app_title": {
        "uz": "Tibbiy narxlar tahlili",
        "ru": "Анализ цен на медуслуги",
        "en": "Healthcare Price Intelligence",
    },
    "app_tagline": {
        "uz": "O'zbekiston klinikalarining ochiq prays-listlari asosidagi "
              "narx tahlili",
        "ru": "Анализ цен по открытым прайс-листам клиник Узбекистана",
        "en": "Price analysis built on published Uzbek clinic price lists",
    },
    "nav_price": {"uz": "Narxni tekshirish", "ru": "Проверка цены",
                  "en": "Price check"},
    "nav_market": {"uz": "Bozor", "ru": "Рынок", "en": "Market"},
    "nav_method": {"uz": "Metodika", "ru": "Методика", "en": "Methodology"},
    "service_label": {"uz": "Xizmat", "ru": "Услуга", "en": "Service"},
    "service_ph": {
        "uz": "Yozing: uzi, mrt, qon tahlili…",
        "ru": "Начните вводить: узи, мрт, анализ крови…",
        "en": "Start typing: ultrasound, mri, blood test…",
    },
    "service_help": {
        "uz": "O'zbek, rus yoki ingliz tilida yozing — tizim mos xizmatlarni topadi.",
        "ru": "Пишите на узбекском, русском или английском — система подберёт совпадения.",
        "en": "Type in Uzbek, Russian or English — matches are found across all three.",
    },
    "region_label": {"uz": "Hudud", "ru": "Регион", "en": "Region"},
    "clinic_label": {"uz": "Klinika (ixtiyoriy)", "ru": "Клиника (необязательно)",
                     "en": "Clinic (optional)"},
    "clinic_any": {"uz": "— istalgan klinika —", "ru": "— любая клиника —",
                   "en": "— any clinic —"},
    "quoted_label": {"uz": "Sizga aytilgan narx (ixtiyoriy)",
                     "ru": "Названная вам цена (необязательно)",
                     "en": "Price you were quoted (optional)"},
    "quoted_help": {
        "uz": "To'ldirsangiz, narx odatiy yoki g'ayrioddiy ekanini ham ko'rsatamiz.",
        "ru": "Если заполнить, покажем также, насколько цена обычна.",
        "en": "Fill this in and we'll also assess how unusual the price is.",
    },
    "suggestions": {"uz": "Mos xizmatlar", "ru": "Подходящие услуги",
                    "en": "Matching services"},
    "no_matches": {"uz": "Mos xizmat topilmadi. Boshqacha yozib ko'ring.",
                   "ru": "Совпадений нет. Попробуйте иначе.",
                   "en": "No matches. Try different wording."},
    "start_typing": {"uz": "Xizmat nomini yozishni boshlang.",
                     "ru": "Начните вводить название услуги.",
                     "en": "Start typing a service name."},
    "expected": {"uz": "Kutilayotgan narx", "ru": "Ожидаемая цена",
                 "en": "Expected price"},
    "range": {"uz": "bozor oralig'i", "ru": "рыночный диапазон",
              "en": "market range"},
    "median": {"uz": "Bozor medianasi", "ru": "Медиана рынка",
               "en": "Market median"},
    "comparables": {"uz": "Taqqoslanadigan e'lonlar", "ru": "Сопоставимых цен",
                    "en": "Comparable listings"},
    "confidence": {"uz": "ishonch", "ru": "уверенность", "en": "confidence"},
    "conf_high": {"uz": "yuqori", "ru": "высокая", "en": "high"},
    "conf_medium": {"uz": "o'rtacha", "ru": "средняя", "en": "medium"},
    "conf_low": {"uz": "past", "ru": "низкая", "en": "low"},
    "conf_very_low": {"uz": "juda past", "ru": "очень низкая", "en": "very low"},
    "quoted": {"uz": "Aytilgan narx", "ru": "Названная цена", "en": "Quoted"},
    "difference": {"uz": "Farq", "ru": "Разница", "en": "Difference"},
    "assessment": {"uz": "Baho", "ru": "Оценка", "en": "Assessment"},
    "typical": {"uz": "ODATIY", "ru": "ОБЫЧНАЯ", "en": "TYPICAL"},
    "somewhat_unusual": {"uz": "BIROZ G'AYRIODDIY", "ru": "НЕСКОЛЬКО НЕОБЫЧНАЯ",
                         "en": "SOMEWHAT UNUSUAL"},
    "unusual": {"uz": "G'AYRIODDIY", "ru": "НЕОБЫЧНАЯ", "en": "UNUSUAL"},
    "highly_unusual": {"uz": "JUDA G'AYRIODDIY", "ru": "ОЧЕНЬ НЕОБЫЧНАЯ",
                       "en": "HIGHLY UNUSUAL"},
    "range_help": {
        "uz": "Taqqoslanadigan xizmatlar narxlarining ~80% shu oraliqqa tushadi. "
              "Bu bozor tarqoqligi, aniq klinika narxi kafolati emas.",
        "ru": "Примерно 80% цен на сопоставимые услуги попадают в этот диапазон. "
              "Это разброс рынка, а не гарантия цены конкретной клиники.",
        "en": "Roughly 80% of listings for comparable services fall in this range. "
              "It describes market spread, not a guarantee about any clinic.",
    },
    "low_data": {
        "uz": "Ma'lumot kam — bu baho faqat taxminiy.",
        "ru": "Мало данных — оценка носит ориентировочный характер.",
        "en": "Limited data — treat this estimate as indicative only.",
    },
    "comparable_listings": {"uz": "Taqqoslanadigan e'lonlar",
                            "ru": "Сопоставимые предложения",
                            "en": "Comparable listings"},
    "col_clinic": {"uz": "Klinika", "ru": "Клиника", "en": "Clinic"},
    "col_region": {"uz": "Hudud", "ru": "Регион", "en": "Region"},
    "col_service": {"uz": "Xizmat", "ru": "Услуга", "en": "Service"},
    "col_price": {"uz": "Narx", "ru": "Цена", "en": "Price"},
    "col_category": {"uz": "Kategoriya", "ru": "Категория", "en": "Category"},
    "disclaimer": {
        "uz": "Baholar e'lon qilingan prays-listlarga asoslanadi va tibbiy yoki "
              "moliyaviy maslahat emas. Tizim faqat statistik g'ayrioddiylikni "
              "aniqlaydi — narx adolatli yoki yo'qligini emas.",
        "ru": "Оценки основаны на опубликованных прайс-листах и не являются "
              "медицинским или финансовым советом. Система определяет только "
              "статистическую необычность, а не справедливость цены.",
        "en": "Estimates are based on published price lists and are not medical "
              "or financial advice. The system identifies statistical unusualness "
              "only — not whether a price is fair.",
    },
    "tab_overview": {"uz": "Umumiy", "ru": "Обзор", "en": "Overview"},
    "tab_regions": {"uz": "Hududlar", "ru": "Регионы", "en": "Regions"},
    "tab_clinics": {"uz": "Klinikalar", "ru": "Клиники", "en": "Clinics"},
    "tab_model": {"uz": "Model", "ru": "Модель", "en": "Model"},
    "listings": {"uz": "e'lonlar", "ru": "предложений", "en": "listings"},
    "clinics": {"uz": "klinikalar", "ru": "клиник", "en": "clinics"},
    "regions": {"uz": "hududlar", "ru": "регионов", "en": "regions"},
    "services": {"uz": "xizmatlar", "ru": "услуг", "en": "services"},
    "coverage_warning": {
        "uz": "Ma'lumotlarning ~86% Toshkentdan. Boshqa hududlar bo'yicha "
              "raqamlar kichik namunaga asoslangan.",
        "ru": "~86% данных — Ташкент. Цифры по другим регионам основаны на "
              "малых выборках.",
        "en": "~86% of data is Tashkent. Figures for other regions rest on "
              "small samples.",
    },
    "clinic_profile_note": {
        "uz": "Ustama xizmat turi, kategoriya va hududni hisobga olgan "
              "modelga nisbatan o'lchanadi. Bu narx profili — sifat reytingi emas.",
        "ru": "Наценка измеряется относительно модели, учитывающей услугу, "
              "категорию и регион. Это ценовой профиль, а не рейтинг качества.",
        "en": "Premium is measured against a model that already accounts for "
              "service, category and region. A pricing profile, not a quality ranking.",
    },
    "limitations": {"uz": "Cheklovlar", "ru": "Ограничения", "en": "Limitations"},
    "premium": {"uz": "Bozorga nisbatan", "ru": "Относительно рынка",
                "en": "vs market"},

    # ---- structure & labelling -------------------------------------------
    "step_service": {"uz": "Xizmatni tanlang", "ru": "Выберите услугу",
                     "en": "Choose a service"},
    "step_context": {"uz": "Qayerda va qancha", "ru": "Где и за сколько",
                     "en": "Where, and for how much"},
    "step_result": {"uz": "Natija", "ru": "Результат", "en": "Result"},
    "published_as": {"uz": "Prays-listda", "ru": "В прайс-листе",
                     "en": "Published as"},
    "estimate_for": {"uz": "Baholanayotgan xizmat", "ru": "Оценка для услуги",
                     "en": "Estimate for"},
    "in_region": {"uz": "hududda", "ru": "в регионе", "en": "in"},
    "based_on": {"uz": "asosida", "ru": "по", "en": "based on"},
    "no_quote_hint": {
        "uz": "Klinika aytgan narxni kiritsangiz, uni bozor bilan solishtiramiz.",
        "ru": "Введите названную клиникой цену — сравним её с рынком.",
        "en": "Enter the price a clinic quoted you and we'll compare it "
              "against the market.",
    },
    "empty_state_title": {
        "uz": "Xizmat nomini yozishdan boshlang",
        "ru": "Начните с названия услуги",
        "en": "Start with a service name",
    },
    "empty_state_body": {
        "uz": "Uch tilning istalganida yozing. Bir necha harfdan keyin "
              "e'lonlar soni va median narx bilan takliflar chiqadi.",
        "ru": "Пишите на любом из трёх языков. После нескольких букв появятся "
              "подсказки с числом предложений и медианной ценой.",
        "en": "Type in any of the three languages. After a few letters you'll "
              "see suggestions with listing counts and median prices.",
    },
    "try_examples": {"uz": "Masalan", "ru": "Например", "en": "Try"},
    "dist_caption": {
        "uz": "log₁₀(so'm) — model shu shkalada o'qitilgan; xom taqsimot "
              "o'ngga juda cho'zilgan va to'g'ridan-to'g'ri o'qib bo'lmaydi.",
        "ru": "log₁₀(сум) — шкала, на которой обучена модель; исходное "
              "распределение слишком скошено вправо, чтобы читать его напрямую.",
        "en": "log₁₀(UZS) — the scale the model is trained on. The raw "
              "distribution is too right-skewed to read directly.",
    },
    "top_categories": {"uz": "Eng yirik kategoriyalar",
                       "ru": "Крупнейшие категории",
                       "en": "Largest categories"},
    "model_comparison": {"uz": "Modellarni taqqoslash",
                         "ru": "Сравнение моделей", "en": "Model comparison"},
    "demo_notice": {
        "uz": "Ochiq demo namunasida ishlamoqda. Model bashoratlari "
              "o'zgarmagan; e'lonlar soni va medianalar qism namunadan.",
        "ru": "Работает на публичной демо-выборке. Прогнозы модели те же; "
              "число предложений и медианы — по подвыборке.",
        "en": "Running on the public demo sample. Model predictions are "
              "unchanged; listing counts and medians come from a subset.",
    },
    "no_model": {
        "uz": "Model artefaktlari topilmadi.",
        "ru": "Артефакты модели не найдены.",
        "en": "Model artifacts not found.",
    },
    "matching_key": {"uz": "Moslashtirish kaliti", "ru": "Ключ сопоставления",
                     "en": "Matching key"},

    # ---- clinic picker ----------------------------------------------------
    "no_listing": {"uz": "narx e'lon qilinmagan", "ru": "цена не опубликована",
                   "en": "no published price"},
    "of": {"uz": "/", "ru": "из", "en": "of"},
    "clinics_offer_this": {
        "uz": "klinika bu xizmatni e'lon qilgan",
        "ru": "клиник публикуют эту услугу",
        "en": "clinics here list this service",
    },

    # ---- what the market figures are based on -----------------------------
    "basis_service": {"uz": "shu xizmat", "ru": "эта услуга",
                      "en": "this service"},
    "basis_family": {"uz": "yaqin xizmatlar", "ru": "близкие услуги",
                     "en": "related services"},
    "basis_region": {"uz": "tanlangan hudud", "ru": "выбранный регион",
                     "en": "selected region"},
    "basis_national": {"uz": "butun mamlakat", "ru": "вся страна",
                       "en": "nationwide"},

    # ---- listings table ---------------------------------------------------
    "where_listed": {"uz": "Kim taklif qiladi", "ru": "Кто предлагает",
                     "en": "Who lists it"},
    "scope_service": {
        "uz": "Aynan shu xizmat, tanlangan hududda — narx bo'yicha tartiblangan.",
        "ru": "Именно эта услуга в выбранном регионе — по возрастанию цены.",
        "en": "This exact service in the selected region, cheapest first.",
    },
    "scope_service_national": {
        "uz": "Aynan shu xizmat, butun mamlakat bo'yicha: tanlangan hududda "
              "yetarli e'lon yo'q.",
        "ru": "Именно эта услуга по всей стране: в выбранном регионе слишком "
              "мало предложений.",
        "en": "This exact service nationwide — too few listings in the "
              "selected region to show it alone.",
    },
    "scope_family": {
        "uz": "Bu xizmat kam uchraydi, shuning uchun unga yaqin xizmatlar "
              "guruhi ko'rsatilgan.",
        "ru": "Эта услуга встречается редко, поэтому показана группа "
              "близких услуг.",
        "en": "This service is rare, so closely related services are shown "
              "instead.",
    },
    "scope_family_national": {
        "uz": "Yaqin xizmatlar guruhi, butun mamlakat bo'yicha.",
        "ru": "Группа близких услуг, по всей стране.",
        "en": "Closely related services, nationwide.",
    },
    "no_listings": {
        "uz": "Bu xizmat uchun e'lon topilmadi — baho faqat xizmat nomi va "
              "guruhiga asoslanadi.",
        "ru": "Предложений по этой услуге нет — оценка построена только по "
              "названию и группе услуги.",
        "en": "No listings for this service — the estimate rests on the "
              "service's name and family alone.",
    },

    # ---- market & methodology --------------------------------------------
    "by_region": {"uz": "Hududlar bo'yicha", "ru": "По регионам",
                  "en": "By region"},
    "significant": {"uz": "statistik ahamiyatli", "ru": "значимо",
                    "en": "significant"},
    "how_it_works": {"uz": "Qanday ishlaydi", "ru": "Как это работает",
                     "en": "How it works"},
    "accuracy": {"uz": "Aniqlik", "ru": "Точность", "en": "Accuracy"},
    "price_distribution": {"uz": "Narxlar taqsimoti",
                           "ru": "Распределение цен",
                           "en": "Price distribution"},
    "method_summary": {
        "uz": "Xizmatlarning 78%i ma'lumotlarda atigi bir marta uchraydi, "
              "shuning uchun narx xizmatning o'z tarixidan emas, uning "
              "nomidan (belgi n-grammalari) va guruhidan, hudud hamda "
              "klinika bilan birga baholanadi. Sinov to'plamidagi hech bir "
              "xizmat o'qitishda ishtirok etmagan, shuning uchun ko'rsatilgan "
              "aniqlik yangi xizmatlarga tegishli. Oraliq konformal "
              "prognozlash bilan qurilgan: nominal 80% qamrov amalda "
              "80.0% chiqdi.",
        "ru": "78% услуг встречаются в данных ровно один раз, поэтому цена "
              "предсказывается не по истории самой услуги, а по её названию "
              "(символьные n-граммы) и группе, вместе с регионом и клиникой. "
              "Ни одна услуга из тестовой выборки не участвовала в обучении, "
              "так что показанная точность относится к новым услугам. "
              "Интервал построен конформным прогнозированием: при номинальных "
              "80% фактическое покрытие составило 80.0%.",
        "en": "78% of services occur exactly once in the data, so a price is "
              "predicted from the service's name (character n-grams) and its "
              "family, together with region and clinic — not from that "
              "service's own price history. No service in the test set "
              "appears in training, so the accuracy shown is accuracy on "
              "services the model has never seen. The interval comes from "
              "split-conformal prediction: at a nominal 80%, measured "
              "coverage was 80.0%.",
    },
    "limits": {
        "uz": "E'lon qilingan narxlar, haqiqatda to'langan summalar emas."
              "|E'lonlarning ~86%i Toshkentdan; butun mamlakat haqida xulosa "
              "chiqarib bo'lmaydi."
              "|Xizmatlarning 78%i bir marta uchraydi — narx xizmat *nomi* va "
              "*guruhi*dan olinadi."
              "|Uskuna, shifokor tajribasi, holat murakkabligi va narxga "
              "kiritilgan qo'shimcha xizmatlar ma'lumotlarda yo'q."
              "|G'ayrioddiy narx — statistik kuzatuv, ortiqcha haq olish "
              "dalili emas."
              "|Bir vaqtdagi kesim: vaqt o'lchami yo'q, shuning uchun trend "
              "yoki inflyatsiya tahlili qilinmaydi.",
        "ru": "Опубликованные прайс-листы, а не фактически уплаченные суммы."
              "|~86% предложений — Ташкент; вывод по всей стране не обоснован."
              "|78% услуг встречаются один раз — цена берётся из *названия* и "
              "*группы* услуги."
              "|Оборудование, опыт специалиста, сложность случая и включённые "
              "в цену услуги в данных отсутствуют."
              "|Необычная цена — статистическое наблюдение, а не "
              "доказательство завышения."
              "|Один срез во времени: динамики и инфляции здесь нет.",
        "en": "Listed prices, not amounts actually paid."
              "|~86% of listings are Tashkent; no nationwide claim is "
              "supported."
              "|78% of services appear exactly once — prices come from "
              "service *text* and *family*, not a service's own price history."
              "|Equipment, specialist seniority, case complexity and bundling "
              "are unobserved."
              "|An unusual price is a statistical observation, never evidence "
              "of overcharging."
              "|A single snapshot: no time dimension, so no trend or "
              "inflation analysis.",
    },

    # Assessment wording. Deliberately non-judgemental in all three languages:
    # the model measures statistical unusualness, never fairness. The English
    # originals live in src/models/inference.py for API consumers; these are
    # the interface-facing translations.
    "interp_typical": {
        "uz": "Bu narx taqqoslanadigan e'lonlarga mos keladi.",
        "ru": "Цена соответствует сопоставимым предложениям.",
        "en": "This price is in line with comparable observations.",
    },
    "interp_somewhat_unusual": {
        "uz": "Bu narx taqqoslanadigan e'lonlardan biroz farq qiladi. "
              "Bunday farq keng tarqalgan va odatda oddiy sabablari bor.",
        "ru": "Цена несколько отличается от сопоставимых предложений. "
              "Такие различия обычны и часто имеют простые объяснения.",
        "en": "Somewhat higher or lower than comparable observations. "
              "Differences of this size are common and usually ordinary.",
    },
    "interp_unusual": {
        "uz": "Bu narx taqqoslanadigan e'lonlarga nisbatan statistik jihatdan "
              "g'ayrioddiy. Bu noto'g'ri narx belgisi emas: uskuna, shifokor "
              "tajribasi va narxga kiritilgan xizmatlar ma'lumotlarda yo'q.",
        "ru": "Цена статистически необычна относительно сопоставимых предложений. "
              "Это не признак неверной цены: оборудование, опыт специалиста и "
              "включённые в цену услуги в данных отсутствуют.",
        "en": "Statistically unusual relative to comparable observations. That "
              "is not evidence of mispricing: equipment, specialist experience "
              "and bundled services are not captured by this dataset.",
    },
    "interp_highly_unusual": {
        "uz": "Bu narx taqqoslanadigan e'lonlardan juda uzoq. Narxga nima "
              "kirishini aniqlashtirish tavsiya etiladi. Bu statistik kuzatuv, "
              "provayder haqidagi hukm emas.",
        "ru": "Цена далека от сопоставимых предложений. Стоит уточнить, что в "
              "неё входит. Это статистическое наблюдение, а не суждение о клинике.",
        "en": "Far from comparable observations. Worth verifying what the price "
              "includes. A statistical observation, not a judgement about the provider.",
    },
}


def t(key: str, lang: str = DEFAULT_LANG) -> str:
    """Translate an interface key. Falls back to Russian, then to the key."""
    entry = UI.get(key)
    if entry is None:
        return key
    return entry.get(lang) or entry.get(DEFAULT_LANG) or key


# --------------------------------------------------------------------------- #
# Cross-language search
# --------------------------------------------------------------------------- #

#: Russian term -> the English and Uzbek words a user might type for it.
#: Keys are the Russian forms that actually occur in the data; values are the
#: query words to expand *into* those forms.
_TERM_ALIASES: dict[str, tuple[str, ...]] = {
    # imaging
    "узи": ("ultrasound", "uzi", "ultratovush", "usg", "sonography", "ultrazvuk"),
    "мрт": ("mri", "mrt", "magnetic", "magnit"),
    "мскт": ("ct", "msct", "kt", "tomography", "tomografiya", "mskt"),
    "рентгенография": ("xray", "x-ray", "rentgen", "radiography", "roentgen"),
    "маммография": ("mammography", "mammografiya"),
    "эхокардиография": ("echocardiography", "echo", "exokardiografiya"),
    "экг": ("ecg", "ekg", "electrocardiogram", "elektrokardiogramma"),
    "ээг": ("eeg", "electroencephalogram"),
    "допплерография": ("doppler", "dopler"),
    # laboratory
    "анализ": ("test", "analysis", "tahlil", "analiz"),
    "крови": ("blood", "qon"),
    "кровь": ("blood", "qon"),
    "мочи": ("urine", "siydik"),
    "моче": ("urine", "siydik"),
    "антитела": ("antibodies", "antibody", "antitela", "antitelalar"),
    "антиген": ("antigen"),
    "гормон": ("hormone", "gormon"),
    "витамин": ("vitamin"),
    "глюкоза": ("glucose", "sugar", "glyukoza", "qand"),
    "холестерин": ("cholesterol", "xolesterin"),
    "гепатит": ("hepatitis", "gepatit"),
    "аллерген": ("allergen", "allergy", "allergiya"),
    "бакпосев": ("culture", "bacterial", "bakposev", "ekish"),
    "мазок": ("smear", "swab", "surtma"),
    "днк": ("dna", "dnk"),
    "белок": ("protein", "oqsil"),
    "скрининг": ("screening", "skrining"),
    "панель": ("panel"),
    "онкомаркер": ("tumor", "oncomarker", "onkomarker"),
    # anatomy
    "головного": ("brain", "head", "bosh", "miya"),
    "мозга": ("brain", "miya"),
    "щитовидной": ("thyroid", "qalqonsimon"),
    "железы": ("gland", "bez"),
    "печени": ("liver", "jigar"),
    "почек": ("kidney", "kidneys", "buyrak"),
    "сердца": ("heart", "cardiac", "yurak"),
    "лёгких": ("lung", "lungs", "opka"),
    "позвоночника": ("spine", "spinal", "umurtqa"),
    "сустава": ("joint", "bogim"),
    "матки": ("uterus", "uterine", "bachadon"),
    "молочных": ("breast", "sut"),
    "брюшной": ("abdominal", "abdomen", "qorin"),
    "полости": ("cavity", "boshliq"),
    "органов": ("organs", "azolar"),
    "сосудов": ("vessels", "vascular", "tomirlar"),
    "плода": ("fetus", "fetal", "homila"),
    "зуба": ("tooth", "dental", "tish"),
    "глаза": ("eye", "ocular", "koz"),
    "носа": ("nose", "nasal", "burun"),
    # procedures & visits
    "консультация": ("consultation", "appointment", "visit", "qabul",
                     "konsultatsiya", "priem"),
    "удаление": ("removal", "remove", "excision", "olib"),
    "лечение": ("treatment", "therapy", "davolash"),
    "операция": ("surgery", "operation", "operatsiya", "jarrohlik"),
    "массаж": ("massage", "massaj"),
    "эпиляция": ("epilation", "hair", "epilyatsiya"),
    "биопсия": ("biopsy", "biopsiya"),
    "пункция": ("puncture", "punksiya"),
    "физиотерапия": ("physiotherapy", "fizioterapiya"),
    # modifiers
    "детск": ("child", "children", "paediatric", "pediatric", "bolalar"),
    "общий": ("general", "complete", "umumiy"),
    "контрастом": ("contrast", "kontrast"),
    "беременности": ("pregnancy", "pregnant", "homiladorlik"),
    "повторн": ("repeat", "follow-up", "takroriy"),
    "первичн": ("initial", "first", "birlamchi"),
}

#: Inverted: query word (lowercase) -> Russian terms to search for.
_QUERY_EXPANSION: dict[str, list[str]] = {}
for _ru, _aliases in _TERM_ALIASES.items():
    if isinstance(_aliases, str):
        _aliases = (_aliases,)
    for _a in _aliases:
        _QUERY_EXPANSION.setdefault(_a.lower(), []).append(_ru)


#: Multi-word queries whose meaning is not the sum of their words. Checked
#: before word-by-word expansion. "qon tahlili" means the complete blood count,
#: which normalization stores as the acronym "оак" — word-wise expansion gives
#: "крови анализ" and never reaches it.
_PHRASE_ALIASES: dict[str, str] = {
    "qon tahlili": "оак",
    "umumiy qon tahlili": "оак",
    "blood test": "оак",
    "complete blood count": "оак",
    "cbc": "оак",
    "анализ крови": "оак",
    "общий анализ крови": "оак",
    "siydik tahlili": "оам",
    "umumiy siydik tahlili": "оам",
    "urine test": "оам",
    "urinalysis": "оам",
    "анализ мочи": "оам",
    "общий анализ мочи": "оам",
    "qon guruhi": "группа крови",
    "blood group": "группа крови",
    "blood type": "группа крови",
    "qand tahlili": "глюкоза",
    "sugar test": "глюкоза",
    "blood sugar": "глюкоза",
    "yurak uzi": "эхокардиография",
    "heart ultrasound": "эхокардиография",
    "bosh miya mrt": "мрт головного мозга",
    "brain mri": "мрт головного мозга",
}

#: Latin -> Cyrillic for Uzbek/Russian typed on a Latin keyboard.
_TRANSLIT = {
    "sh": "ш", "ch": "ч", "yo": "ё", "yu": "ю", "ya": "я", "ts": "ц",
    "kh": "х", "zh": "ж", "a": "а", "b": "б", "v": "в", "g": "г", "d": "д",
    "e": "е", "z": "з", "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м",
    "n": "н", "o": "о", "p": "п", "r": "р", "s": "с", "t": "т", "u": "у",
    "f": "ф", "h": "х", "q": "к", "y": "й", "c": "к", "x": "х", "w": "в",
}
_TRANSLIT_RE = re.compile("|".join(sorted(_TRANSLIT, key=len, reverse=True)))


def transliterate(text: str) -> str:
    """Latin -> Cyrillic, for queries typed on a Latin keyboard.

    Examples
    --------
    >>> transliterate("uzi")
    'узи'
    >>> transliterate("massaj")
    'массаж'
    """
    return _TRANSLIT_RE.sub(lambda m: _TRANSLIT[m.group(0)], text.lower())


def expand_query(query: str) -> list[str]:
    """Return query variants to match against the Russian service vocabulary.

    The original query always comes first, so a Russian query is unaffected. An
    English or Uzbek query additionally yields its Russian equivalents, and a
    Latin-script query yields its transliteration.

    Examples
    --------
    >>> "мрт головного" in " ".join(expand_query("mri brain"))
    True
    >>> "узи" in " ".join(expand_query("ultrasound"))
    True
    >>> expand_query("узи почек")[0]
    'узи почек'
    """
    q = unicodedata.normalize("NFKC", query).strip().lower()
    if not q:
        return []

    words = re.findall(r"[^\W_]+", q)
    has_cyrillic = bool(re.search(r"[а-яё]", q))

    # Whole-phrase match wins outright: it encodes an intent that word-by-word
    # expansion cannot reconstruct.
    phrase_hit = _PHRASE_ALIASES.get(" ".join(words))
    if phrase_hit:
        return [phrase_hit, q]

    # Word-by-word expansion into Russian.
    translated: list[str] = []
    n_translated = 0
    for w in words:
        options = _QUERY_EXPANSION.get(w)
        if options:
            translated.append(options[0])
            n_translated += 1
        else:
            translated.append(w)
    translation = " ".join(translated) if n_translated else None

    # Ordering matters: variant 0 is scored without penalty. For a Latin-script
    # query that translates cleanly, the *translation* is the better intent —
    # someone typing "blood test" wants "анализ крови", not the handful of
    # services that happen to contain the English word "blood". Putting the
    # raw query first made exactly that mistake.
    prefer_translation = (
        translation is not None and not has_cyrillic
        and n_translated >= max(1, len(words) // 2)
    )
    variants = [translation, q] if prefer_translation else [q]
    if not prefer_translation and translation:
        variants.append(translation)

    # A purely Latin query may simply be Cyrillic typed on a Latin keyboard.
    if words and all(re.fullmatch(r"[a-z0-9\-]+", w) for w in words):
        tr = transliterate(q)
        if tr != q:
            variants.append(tr)

    # Individual expansions widen recall for multi-sense words.
    for w in words:
        for opt in _QUERY_EXPANSION.get(w, [])[:2]:
            if opt not in variants:
                variants.append(opt)

    seen, out = set(), []
    for v in variants:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out
