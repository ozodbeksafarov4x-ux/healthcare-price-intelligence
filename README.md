# Healthcare Price Intelligence & Anomaly Detection

Estimating expected prices, calibrated market ranges and statistically unusual
pricing for healthcare services in Uzbekistan, from **76,673 published price listings** across
**319 clinics** and **9 regions**.

> Estimates describe *published price lists*, not amounts actually paid. The
> system identifies statistical unusualness relative to comparable listings. It
> cannot and does not determine whether a price is fair or justified.

---

## The problem

Healthcare pricing in Uzbekistan is fragmented across hundreds of clinic
websites with no shared taxonomy. A patient has no practical way to know what a
procedure typically costs, and no way to tell whether a quote is ordinary.

The technical problem underneath is harder than it first appears, and it
defines the whole project:

**78.5% of services in this dataset appear exactly once.**

A model trained on exact service strings would memorise historical prices,
score well on a random split, and be useless in production — because nearly
every real query is for a service it has never seen.

---

## Data

| Source | Role | Raw rows | In primary model |
|---|---|---|---|
| Med24 | Primary multi-clinic market data | 105,639 | 76,673 |
| MTM | Single provider, resident/non-resident tiers | 732 | 0 (supplementary) |
| BMTM | Paediatric/surgical provider, price tiers | 2,844 | 0 (supplementary) |
| Vitros | Laboratory list | 386 | 0 (duplicate — see below) |

Each source was collected with its own scraper in [`scrapers/`](scrapers/) (July–August 2026):
the Med24 JSON API through `requests` with a thread pool, and the MTM, BMTM and
Vitros price pages through Selenium and BeautifulSoup.

**Primary modelling dataset: 76,673 listings** ·
319 clinics · 9 regions ·
50 categories · 42,123 canonical services ·
10,079 service families.

### Data quality decisions

| Issue | Count | Decision |
|---|---|---|
| Price on request | 28,658 | Unavailable, **not** zero |
| Zero-price placeholders | 48 | Reclassified as unavailable |
| "Starting from" prices | 228 | Flagged as lower bounds, excluded from exact-price target |
| Implausibly low (1 UZS COVID tests, 100 UZS rubella) | 33 | Excluded as data-quality artifacts |
| High-value listings ≥50M UZS | 91 | **Retained.** Manual review confirmed genuine (implants, CRT-D devices, genomic panels). Excluding them would truncate the target. |
| Repeat listings (same clinic+service, different category) | 732 | Retained; grouped so they cannot straddle a split |
| Conflicting prices for one clinic+service | 383 | Both retained — never silently resolved |

### Source duplication

Standalone Vitros was found to duplicate the Med24 "Vitros Diagnostics" listing:
**155 comparable services, 100% identical prices.** It is excluded from the
primary dataset and retained as supplementary data.

The discriminating test was *price identity*, not name overlap. A different
clinic matched **more** Vitros service names (249, 85%) but agreed on only 7.2%
of prices — shared laboratory menu, different provider. Ranking by name overlap
alone would have flagged the wrong clinic. MTM and BMTM showed no meaningful
overlap with any Med24 clinic and were **not** removed.

---

## Service normalization — what worked and what didn't

| Level | Unique | Singletons | n≥10 | n≥50 | % rows in n≥10 |
|---|---|---|---|---|---|
| Formatting only (baseline) | 45,267 | 35,535 | 607 | 50 | 17.7% |
| + homoglyph, abbreviation, catalogue-noise rules | 44,530 | 34,725 | 628 | 51 | 18.4% |
| + attribute-guarded fuzzy clustering | 42,123 | 32,164 | 721 | 57 | 20.9% |
| Hierarchical family level | 10,079 | 5,124 | 1,185 | 287 | 75.9% |

**Text normalization barely moved the needle.** Homoglyph repair (real cases
like `anti-ureаplasma` carrying a Cyrillic `а`), abbreviation unification
(`узд`→`узи`, `а-тела`→`антитела`, `jg`→`ig`) and catalogue-code stripping
reduced unique services by only a few percent. The sparsity is *structural* —
clinics genuinely publish unique, highly specific descriptions.

**Fuzzy clustering had to be rebuilt.** A first attempt using
`token_set_ratio` collapsed the vocabulary from 44.5k to 20k, which looked like
a triumph and was a catastrophe: that scorer rates a string against a superset
of its tokens as a perfect 100, so short names absorbed longer ones. Audited
output included `гепатит а` merged with `гепатит в` (different diseases) and
`удаление вмс` merged with `удаление опухолей свыше 10 см`.

The rebuilt version uses length-sensitive `ratio` plus two guards — an
**attribute guard** (contrast, anesthesia, age, laterality, complexity must
match) and a **bidirectional token-coverage guard** (every token needs a
counterpart in the other string; tokens ≤4 chars must match exactly, which is
what keeps `лпнп`/LDL apart from `лпонп`/VLDL). The guards rejected **87% of
candidate pairs**.

**The family level is the real answer.** Only 21% of listings sit in a service
with 10+ observations, but 76% sit in a *family* with 10+. That is what makes
sparse services priceable at all.

---

## Modelling problem

Variance decomposition determined the design:

- **79.6%** of log-price variance is *between* services → the service text is
  the dominant signal.
- Clinic identity explains a further **35%** of the remaining within-service
  variance → provider matters and is learnable.
- Median coefficient of variation for one service across clinics: **0.30** →
  that is the irreducible market spread any honest interval must show.

So the task is: **predict `log1p(price)` from service text + provider + region
+ category + family + extracted medical attributes.** Character n-grams are the
generalization mechanism — an unseen `МРТ ... с контрастом` shares evidence with
every other `МРТ` and every other `с контрастом` listing.

A single model serves all four scenarios; the **splits** are what test them.

---

## Validation

| Regime | Question | Held out |
|---|---|---|
| `random` | Reference point only — deliberately optimistic | nothing |
| `group_service` | Can it price a never-before-seen service? | whole services |
| `group_clinic` | Can it price for a never-before-seen clinic? | whole clinics |
| `group_both` | Strictest: neither shared | services **and** clinics |

Every split is asserted disjoint before any metric is computed
(`src/evaluation/splits.py::assert_no_leakage`), and the audit is written to
`reports/results/leakage_audit.json`. All target-derived statistics — including
every baseline median — are fitted inside the training fold only, which is
verified by tests that tamper with test-fold prices and assert predictions are
unchanged.

---

## Results

### Best model per validation regime

| Validation regime | Best model | MAE (UZS) | Median AE | R² | log RMSE |
|---|---|---|---|---|---|
| random | lightgbm | 447,383 | 31,624 | 0.533 | 0.529 |
| group_clinic | ridge_text_strong | 389,342 | 47,418 | 0.396 | 0.669 |
| group_service | lightgbm | 440,654 | 36,299 | 0.634 | 0.585 |
| group_both | ridge_text_strong | 755,740 | 49,373 | 0.222 | 0.773 |

### Did machine learning beat the statistical baselines?

| Validation | Best baseline MAE | Best ML MAE | ML improvement |
|---|---|---|---|
| random | 577,087 | 447,383 | +22.5% |
| group_clinic | 435,415 | 389,342 | +10.6% |
| group_service | 582,596 | 440,654 | +24.4% |
| group_both | 813,580 | 755,740 | +7.1% |

### Full comparison

| Model | Validation | MAE (UZS) | Median AE | RMSE | R² | log RMSE | within 1.5× |
|---|---|---|---|---|---|---|---|
| lightgbm | random | 447,383 | 31,624 | 2,750,295 | 0.533 | 0.529 | 73.1% |
| ridge_text_strong | random | 482,734 | 33,871 | 2,990,450 | 0.448 | 0.520 | 72.2% |
| ridge_text | random | 503,357 | 32,364 | 3,392,768 | 0.289 | 0.538 | 72.8% |
| elasticnet_text | random | 510,565 | 36,124 | 2,999,374 | 0.444 | 0.534 | 70.2% |
| lightgbm__raw | random | 518,477 | 89,755 | 2,416,620 | 0.639 | 0.952 | 47.4% |
| baseline_service_region_median | random | 577,087 | 45,000 | 3,084,270 | 0.413 | 0.806 | 62.8% |
| baseline_service_median | random | 582,701 | 45,000 | 3,103,767 | 0.405 | 0.807 | 62.5% |
| catboost | random | 593,670 | 39,548 | 3,266,684 | 0.341 | 0.630 | 63.8% |
| random_forest | random | 595,105 | 41,866 | 3,333,280 | 0.314 | 0.684 | 64.3% |
| ridge_text__raw | random | 683,639 | 154,985 | 2,506,966 | 0.612 | 1.197 | 42.3% |
| baseline_region_category_median | random | 846,054 | 80,000 | 3,900,321 | 0.061 | 1.197 | 39.7% |
| baseline_category_median | random | 852,139 | 80,000 | 3,917,115 | 0.052 | 1.218 | 37.1% |
| baseline_global_median | random | 916,131 | 90,000 | 4,113,004 | -0.045 | 1.439 | 32.7% |
| ridge_text_strong | group_clinic | 389,342 | 47,418 | 1,793,133 | 0.396 | 0.669 | 58.5% |
| elasticnet_text | group_clinic | 421,551 | 56,479 | 1,828,083 | 0.373 | 0.758 | 47.7% |
| ridge_text | group_clinic | 423,096 | 47,107 | 2,225,822 | 0.070 | 0.693 | 60.1% |
| baseline_service_median | group_clinic | 435,415 | 49,000 | 1,889,829 | 0.329 | 0.805 | 60.1% |
| baseline_service_region_median | group_clinic | 438,761 | 49,950 | 1,881,818 | 0.335 | 0.814 | 60.5% |
| random_forest | group_clinic | 486,672 | 60,146 | 2,044,095 | 0.216 | 0.819 | 53.4% |
| catboost | group_clinic | 501,068 | 61,973 | 2,105,380 | 0.168 | 0.782 | 51.5% |
| lightgbm | group_clinic | 511,942 | 73,185 | 2,069,657 | 0.196 | 0.833 | 49.3% |
| baseline_category_median | group_clinic | 595,997 | 75,000 | 2,251,646 | 0.048 | 1.185 | 37.8% |
| baseline_region_category_median | group_clinic | 599,250 | 80,000 | 2,264,119 | 0.038 | 1.196 | 36.3% |
| baseline_global_median | group_clinic | 634,746 | 90,000 | 2,378,517 | -0.062 | 1.334 | 33.2% |
| lightgbm__raw | group_clinic | 822,052 | 554,893 | 1,890,739 | 0.329 | 1.682 | 10.9% |
| ridge_text__raw | group_clinic | 866,023 | 308,487 | 2,126,690 | 0.151 | 1.602 | 22.5% |
| lightgbm | group_service | 440,654 | 36,299 | 2,301,197 | 0.634 | 0.585 | 68.9% |
| ridge_text_strong | group_service | 488,975 | 40,175 | 2,701,870 | 0.496 | 0.576 | 66.9% |
| elasticnet_text | group_service | 511,901 | 40,813 | 2,734,371 | 0.484 | 0.582 | 65.7% |
| ridge_text | group_service | 516,741 | 42,055 | 3,078,297 | 0.346 | 0.611 | 65.3% |
| catboost | group_service | 561,734 | 44,326 | 2,870,146 | 0.431 | 0.660 | 60.7% |
| lightgbm__raw | group_service | 571,749 | 106,087 | 2,083,912 | 0.700 | 1.024 | 43.5% |
| random_forest | group_service | 580,168 | 48,541 | 2,933,396 | 0.406 | 0.734 | 58.2% |
| baseline_service_region_median | group_service | 582,596 | 52,000 | 2,820,892 | 0.451 | 0.854 | 56.5% |
| baseline_service_median | group_service | 584,989 | 52,500 | 2,826,984 | 0.448 | 0.855 | 56.1% |
| baseline_region_category_median | group_service | 817,336 | 80,000 | 3,649,362 | 0.080 | 1.187 | 40.1% |
| baseline_category_median | group_service | 825,462 | 80,000 | 3,668,592 | 0.071 | 1.204 | 37.4% |
| ridge_text__raw | group_service | 884,046 | 331,150 | 2,322,772 | 0.627 | 1.474 | 28.5% |
| baseline_global_median | group_service | 891,558 | 90,000 | 3,894,176 | -0.047 | 1.436 | 32.4% |
| ridge_text_strong | group_both | 755,740 | 49,373 | 3,772,019 | 0.222 | 0.773 | 53.5% |
| ridge_text | group_both | 778,442 | 55,662 | 3,962,053 | 0.141 | 0.815 | 51.5% |
| elasticnet_text | group_both | 804,713 | 50,493 | 3,876,540 | 0.178 | 0.863 | 47.8% |
| baseline_service_median | group_both | 813,580 | 65,000 | 3,667,932 | 0.264 | 0.983 | 49.5% |
| baseline_service_region_median | group_both | 818,509 | 65,000 | 3,673,680 | 0.262 | 0.993 | 49.5% |
| catboost | group_both | 868,736 | 71,821 | 4,032,715 | 0.111 | 0.935 | 42.8% |
| lightgbm | group_both | 875,008 | 71,809 | 4,051,406 | 0.102 | 0.958 | 46.2% |
| random_forest | group_both | 890,872 | 69,250 | 4,129,334 | 0.067 | 1.027 | 45.6% |
| baseline_category_median | group_both | 918,358 | 81,000 | 3,998,826 | 0.125 | 1.177 | 37.3% |
| baseline_region_category_median | group_both | 920,280 | 80,000 | 4,023,592 | 0.115 | 1.178 | 37.1% |
| baseline_global_median | group_both | 1,012,102 | 90,000 | 4,378,618 | -0.049 | 1.477 | 30.8% |
| lightgbm__raw | group_both | 1,174,736 | 553,898 | 3,728,174 | 0.240 | 1.792 | 11.8% |
| ridge_text__raw | group_both | 1,216,448 | 383,937 | 3,468,103 | 0.342 | 1.602 | 22.5% |

---

## Final model

**ridge_text_strong** — Ridge with heavier regularisation, for unseen-group robustness

- Target: `log1p(price)` (log transform validated empirically, not assumed)
- Trained on 46,004 listings; 15,336
  held out for calibration; 15,333 for the final test
- Split: three-way grouped by service_canonical_id

### Held-out test performance

| Metric | Value |
|---|---|
| MAE | 514,091 UZS |
| Median absolute error | 41,662 UZS |
| RMSE | 3,441,877 UZS |
| R² | 0.200 |
| SMAPE | 37.8% |
| log RMSE | 0.600 |
| Within 1.5× of actual | 64.7% |
| Within 2× of actual | 83.4% |

No service in the test set appears anywhere in training.

---

## Uncertainty

Split-conformal prediction on log residuals: distribution-free coverage with no
normality assumption, calibrated on a fold the model never saw. Working on the
log scale makes intervals *multiplicative*, which is the natural shape for a
right-skewed price target. A locally-adaptive variant widens intervals where
family support is thin.

**Nominal 80% → empirical 80.0%**,
median width 2.96×.

| Nominal coverage | Empirical coverage | Median width (×) |
|---|---|---|
| 50% | 49.7% | 1.66× |
| 60% | 60.0% | 1.91× |
| 70% | 69.4% | 2.29× |
| 80% | 80.0% | 2.96× |
| 90% | 90.1% | 4.77× |
| 95% | 95.2% | 8.12× |

---

## Anomaly detection

Anomaly score = robust z-score of the log residual, scaled by a MAD-based
estimate of spread. MAD rather than standard deviation because the residual
distribution *contains* the outliers being sought; a non-robust scale would be
inflated by them and mask the very cases of interest.

Thresholds are calibrated from the empirical residual distribution. A fixed
"20% deviation = anomaly" rule is explicitly rejected: 20% is unremarkable for
surgery and extreme for a standard blood panel.

| Method | Flag rate % | Defined on % | Agreement with primary % | Note |
|---|---|---|---|---|
| residual_robust_z (primary) | 2.65 | 100.0 | 100.0 | conditions on the service; detects unusual price given what it is |
| service_iqr | 4.12 | 26.8 | 96.1 | model-free but undefined for sparse services |
| isolation_forest | 5.00 | 100.0 | 92.4 | flags unusual feature combinations, not unusual prices |

The comparison is instructive — Isolation Forest flags unusual *feature
combinations*, which is a different question from unusual *pricing*, and the
two methods disagree substantially.

---

## Clinic pricing profiles

Ranking clinics by median price measures case mix, not pricing. Instead,
profiles are computed against a **clinic-blind twin model** — same architecture
and features minus `clinic` — so the residual answers "does this clinic price
*the same kind of work* above or below the market".

225 clinics have enough listings ({>=}25) to profile; 158 have a bootstrap
confidence interval excluding zero.

After this adjustment, **regional differences all but disappear** (every region
within ±5% of the market level). Raw regional price gaps are therefore almost
entirely a *service-mix* effect, not a regional pricing effect — a conclusion
the naive median-by-region comparison would have got backwards.

### Regional price levels

| Region | Listings | Clinics | % of data | Price level vs market |
|---|---|---|---|---|
| г. Ташкент | 65,788 | 278 | 85.8% | -0.7% |
| Самаркандская область | 5,297 | 18 | 6.9% | +1.7% |
| Ташкентская область | 2,770 | 8 | 3.6% | -0.3% |
| Андижанская область | 1,292 | 6 | 1.7% | +4.5% |
| Каракалпакстан | 607 | 1 | 0.8% | +1.5% |
| Джизакская область | 382 | 2 | 0.5% | +1.1% |
| Ферганская область | 311 | 2 | 0.4% | +0.4% |
| Бухарская область | 166 | 1 | 0.2% | -1.7% |
| Наманганская область | 60 | 3 | 0.1% | -1.1% |

---

## Interpretability

| Feature block | # features | MAE increase when shuffled | % increase |
|---|---|---|---|
| service text (TF-IDF) | 127215 | 533,807 | 103.4% |
| clinic | 280 | 73,927 | 14.3% |
| category | 49 | 65,851 | 12.7% |
| service family | 2294 | 22,962 | 4.4% |
| medical attributes | 27 | 21,838 | 4.2% |
| group | 2 | 11,691 | 2.3% |
| frequency encodings | 4 | 10,505 | 2.0% |
| region | 9 | 9,543 | 1.8% |
| text shape | 4 | 2,887 | 0.6% |

Blocks are permuted together — permuting 160 mutually-redundant SVD components
one at a time would badly understate the text block.

---

## Limitations

- **Listed prices, not transacted prices.** Actual amounts paid may differ.
- **Geographic concentration.** Tashkent supplies ~86% of listings and 278 of
  319 clinics. No nationwide claim is supported.
- **Extreme service sparsity.** Most services appear once; the model prices
  from text and family, not from a service's own price history.
- **Unobserved price drivers.** Equipment, specialist seniority, case
  complexity and bundling are absent from the data and plausibly explain many
  flagged anomalies.
- **Anomaly ≠ overcharging.** The system measures statistical unusualness only.
- **No time dimension.** A single snapshot; no inflation or trend analysis.
- **266 of 620 Med24 clinics publish no prices at all** — every listing is
  "price on request". The effective clinic universe is 319,
  not 620, and clinics that publish prices may not be representative.
- **R² is low (0.20) and that is expected.** It is dominated by a handful of
  listings in the tens of millions; MAE, median AE and log RMSE are the
  informative numbers on a target spanning five orders of magnitude.
- **Novel, highly specific service names regress toward the family level.** A
  long unseen description is priced largely from its family, which can diverge
  from the empirical family median. The application shows both figures side by
  side rather than hiding the disagreement.
- **SGD-ElasticNet proved numerically unstable** on this feature space even
  after scaling; Ridge is the stable linear representative.

---

## Project structure

```
healthcare-price-intelligence/
├── train.py                  fit final model, save all artifacts
├── evaluate.py               reproduce every table and figure
├── make_readme.py            regenerate this file from computed results
├── scrapers/                 one notebook per source (requests, Selenium)
├── data/{raw,interim,processed}/
├── src/
│   ├── config.py             paths, cleaning thresholds, schema
│   ├── cleaning/             price rules, per-source loaders, duplication
│   ├── matching/             normalization, attribute extraction, clustering
│   ├── features/             leakage-safe transformers
│   ├── models/               baselines, model zoo, conformal, inference
│   ├── evaluation/           splits, metrics, interpretability
│   └── anomaly/              residual and comparator detectors
├── app/
│   ├── streamlit_app.py      2-page analyst UI
│   ├── api.py                FastAPI inference service
│   ├── telegram_bot.py       Telegram bot
│   └── web/                  landing page + Telegram Mini App
├── models/                   saved artifacts (rebuildable)
├── reports/{results,figures}/
└── tests/                    126 tests
```

---

## Reproduce

```bash
pip install -r requirements.txt

python -m src.cleaning.pipeline      # raw -> cleaned unified dataset
python -m src.matching.pipeline      # normalization + canonical IDs
python -m src.models.experiments     # model x validation-regime grid
python train.py                      # fit final model, save artifacts
python evaluate.py                   # regenerate reports and figures
python make_readme.py                # regenerate this README

pytest                               # full test suite
```

### Run the applications

```bash
streamlit run app/streamlit_app.py             # analyst UI

uvicorn app.api:app --port 8000                # API + landing page + Mini App
#   http://localhost:8000/         landing page
#   http://localhost:8000/miniapp  Telegram Mini App
#   http://localhost:8000/docs     OpenAPI docs

export TELEGRAM_BOT_TOKEN="..."                # Telegram bot
export MINIAPP_URL="https://<public-host>/miniapp"
python app/telegram_bot.py
```

---

## Data availability

Raw scraped datasets are **not** committed. `data/raw/` is gitignored and the
pipeline reproduces every derived artifact from it. The scrapers that collected
the data (`scrapers/`), the schema, all preprocessing code and the full
reporting stack are included, so the methodology is fully inspectable without
redistributing the source data.
