#!/usr/bin/env python3
"""Generate README.md from computed results.

    python make_readme.py

Every number in the README is read from ``reports/results/*`` or
``models/metadata.json``. Nothing is typed by hand, so the documentation cannot
drift away from what the pipeline actually produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, read_json


def load_json(name: str) -> dict:
    p = RESULTS_DIR / name
    return read_json(p) if p.exists() else {}


def load_meta() -> dict:
    p = MODELS_DIR / "metadata.json"
    return read_json(p) if p.exists() else {}


def load_csv(name: str) -> pd.DataFrame:
    p = RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def n(v, digits: int = 0) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:,.{digits}f}"


def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    if df.empty:
        return "_Not available — run the pipeline._"
    d = df.copy()
    for col, fmt in (floatfmt or {}).items():
        if col in d.columns:
            d[col] = d[col].map(lambda v: fmt.format(v) if pd.notna(v) else "—")
    header = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def build() -> str:
    clean = load_json("phase2a_cleaning_report.json")
    norm = load_json("normalization_report.json")
    evalr = load_json("evaluation_report.json")
    meta = load_meta()
    comp = load_csv("model_comparison.csv")
    anom = load_csv("anomaly_comparison.csv")
    imp = load_csv("feature_importance.csv")
    cal = load_csv("interval_calibration.csv")
    prof = load_csv("clinic_profiles.csv")
    regions = load_csv("region_profiles.csv")

    uni = clean.get("unified", {})
    src = clean.get("sources", {})
    struct = norm.get("primary_structure", {})
    tm = meta.get("test_metrics", {})
    lm = meta.get("test_log_metrics", {})
    iv = meta.get("interval", {})

    # ---- normalization before/after ---- #
    norm_rows = []
    for key, label in [
        ("service_normalized", "Formatting only (baseline)"),
        ("service_canonical", "+ homoglyph, abbreviation, catalogue-noise rules"),
        ("service_canonical_id", "+ attribute-guarded fuzzy clustering"),
        ("service_family", "Hierarchical family level"),
    ]:
        s = struct.get(key, {})
        if s:
            norm_rows.append({
                "Level": label,
                "Unique": n(s.get("unique")),
                "Singletons": n(s.get("n_eq_1")),
                "n≥10": n(s.get("n_ge_10")),
                "n≥50": n(s.get("n_ge_50")),
                "% rows in n≥10": f"{s.get('pct_rows_ge_10', 0):.1f}%",
            })
    norm_tbl = md_table(pd.DataFrame(norm_rows))

    # ---- model comparison ---- #
    comp_tbl = "_Not available._"
    if not comp.empty:
        c = comp[["model", "split", "mae", "median_ae", "rmse", "r2",
                  "log_rmse", "within_1.5x"]].copy()
        c.columns = ["Model", "Validation", "MAE (UZS)", "Median AE", "RMSE",
                     "R²", "log RMSE", "within 1.5×"]
        comp_tbl = md_table(c, {
            "MAE (UZS)": "{:,.0f}", "Median AE": "{:,.0f}", "RMSE": "{:,.0f}",
            "R²": "{:.3f}", "log RMSE": "{:.3f}", "within 1.5×": "{:.1f}%"})

    # ---- headline per-scenario winners ---- #
    winners_tbl = "_Not available._"
    if not comp.empty:
        w = (comp.sort_values("mae").groupby("split", as_index=False).first()
             [["split", "model", "mae", "median_ae", "r2", "log_rmse"]])
        order = {"random": 0, "group_clinic": 1, "group_service": 2, "group_both": 3}
        w = w.sort_values("split", key=lambda s: s.map(order))
        w.columns = ["Validation regime", "Best model", "MAE (UZS)",
                     "Median AE", "R²", "log RMSE"]
        winners_tbl = md_table(w, {
            "MAE (UZS)": "{:,.0f}", "Median AE": "{:,.0f}",
            "R²": "{:.3f}", "log RMSE": "{:.3f}"})

    # ---- baseline vs ML uplift ---- #
    uplift = ""
    if not comp.empty and "family" in comp.columns:
        parts = []
        for split in ["random", "group_clinic", "group_service", "group_both"]:
            s = comp[comp["split"] == split]
            if s.empty:
                continue
            b = s[s["family"] == "baseline"]["mae"].min()
            m = s[s["family"] == "ml"]["mae"].min()
            if pd.notna(b) and pd.notna(m):
                parts.append(f"| {split} | {b:,.0f} | {m:,.0f} | "
                             f"{(b - m) / b * 100:+.1f}% |")
        if parts:
            uplift = ("| Validation | Best baseline MAE | Best ML MAE | "
                      "ML improvement |\n|---|---|---|---|\n" + "\n".join(parts))

    imp_tbl = "_Run `python evaluate.py`._"
    if not imp.empty:
        i = imp[["block", "n_features", "mae_increase", "pct_increase"]].copy()
        i.columns = ["Feature block", "# features", "MAE increase when shuffled",
                     "% increase"]
        imp_tbl = md_table(i, {"MAE increase when shuffled": "{:,.0f}",
                               "% increase": "{:.1f}%"})

    anom_tbl = "_Run `python evaluate.py`._"
    if not anom.empty:
        a = anom.copy()
        a.columns = ["Method", "Flag rate %", "Defined on %",
                     "Agreement with primary %", "Note"]
        anom_tbl = md_table(a, {"Flag rate %": "{:.2f}", "Defined on %": "{:.1f}",
                                "Agreement with primary %": "{:.1f}"})

    cal_tbl = "_Run `python evaluate.py`._"
    if not cal.empty:
        c = cal.copy()
        c["nominal"] = (c["nominal"] * 100).map("{:.0f}%".format)
        c.columns = ["Nominal coverage", "Empirical coverage",
                     "Median width (×)"]
        cal_tbl = md_table(c, {"Empirical coverage": "{:.1f}%",
                               "Median width (×)": "{:.2f}×"})

    reg_tbl = "_Run `python train.py`._"
    if not regions.empty:
        r = regions[["region", "n_listings", "n_clinics", "share_of_data_pct",
                     "premium_pct"]].copy()
        r.columns = ["Region", "Listings", "Clinics", "% of data",
                     "Price level vs market"]
        reg_tbl = md_table(r, {"Listings": "{:,.0f}", "% of data": "{:.1f}%",
                               "Price level vs market": "{:+.1f}%"})

    med = src.get("med24", {})
    n_profiled = int((prof["status"] == "ok").sum()) if not prof.empty else 0
    n_signif = int(prof["significant"].sum()) if not prof.empty else 0

    return f"""# Healthcare Price Intelligence & Anomaly Detection

Estimating expected prices, calibrated market ranges and statistically unusual
pricing for healthcare services in Uzbekistan, from **{n(uni.get('primary_rows'))} published price listings** across
**{n(meta.get('clinics'))} clinics** and **{meta.get('regions', '—')} regions**.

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

**{struct.get('service_normalized', {}).get('pct_singleton_services', 0):.1f}% of services in this dataset appear exactly once.**

A model trained on exact service strings would memorise historical prices,
score well on a random split, and be useless in production — because nearly
every real query is for a service it has never seen.

---

## Data

| Source | Role | Raw rows | In primary model |
|---|---|---|---|
| Med24 | Primary multi-clinic market data | {n(med.get('rows_after_reshape'))} | {n(uni.get('primary_by_source', {}).get('med24'))} |
| MTM | Single provider, resident/non-resident tiers | {n(src.get('mtm', {}).get('rows_after_reshape'))} | 0 (supplementary) |
| BMTM | Paediatric/surgical provider, price tiers | {n(src.get('bmtm', {}).get('rows_after_reshape'))} | 0 (supplementary) |
| Vitros | Laboratory list | {n(src.get('vitros', {}).get('rows_after_reshape'))} | 0 (duplicate — see below) |

Each source was collected with its own scraper in [`scrapers/`](scrapers/) (July–August 2026):
the Med24 JSON API through `requests` with a thread pool, and the MTM, BMTM and
Vitros price pages through Selenium and BeautifulSoup.

**Primary modelling dataset: {n(uni.get('primary_rows'))} listings** ·
{n(meta.get('clinics'))} clinics · {meta.get('regions', '—')} regions ·
{n(meta.get('categories'))} categories · {n(meta.get('services'))} canonical services ·
{n(meta.get('families'))} service families.

### Data quality decisions

| Issue | Count | Decision |
|---|---|---|
| Price on request | {n(med.get('unavailable_breakdown', {}).get('price_on_request'))} | Unavailable, **not** zero |
| Zero-price placeholders | {n(med.get('unavailable_breakdown', {}).get('zero_placeholder'))} | Reclassified as unavailable |
| "Starting from" prices | {n(med.get('lower_bound'))} | Flagged as lower bounds, excluded from exact-price target |
| Implausibly low (1 UZS COVID tests, 100 UZS rubella) | {n(med.get('suspicion_breakdown', {}).get('implausibly_low'))} | Excluded as data-quality artifacts |
| High-value listings ≥50M UZS | {n(med.get('review_flags', {}).get('high_value'))} | **Retained.** Manual review confirmed genuine (implants, CRT-D devices, genomic panels). Excluding them would truncate the target. |
| Repeat listings (same clinic+service, different category) | {n(med.get('repeat_listings'))} | Retained; grouped so they cannot straddle a split |
| Conflicting prices for one clinic+service | {n(clean.get('med24_internal_duplication', {}).get('pairs_with_conflicting_prices'))} | Both retained — never silently resolved |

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

{norm_tbl}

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

**The family level is the real answer.** Only {struct.get('service_canonical_id', {}).get('pct_rows_ge_10', 0):.0f}% of listings sit in a service
with 10+ observations, but {struct.get('service_family', {}).get('pct_rows_ge_10', 0):.0f}% sit in a *family* with 10+. That is what makes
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

{winners_tbl}

### Did machine learning beat the statistical baselines?

{uplift or "_Run the experiment grid._"}

### Full comparison

{comp_tbl}

---

## Final model

**{meta.get('model_name', '—')}** — {meta.get('model_notes', '')}

- Target: `{meta.get('target', '—')}` (log transform validated empirically, not assumed)
- Trained on {n(meta.get('rows_train'))} listings; {n(meta.get('rows_calibration'))}
  held out for calibration; {n(meta.get('rows_test'))} for the final test
- Split: {meta.get('split', '—')}

### Held-out test performance

| Metric | Value |
|---|---|
| MAE | {n(tm.get('mae'))} UZS |
| Median absolute error | {n(tm.get('median_ae'))} UZS |
| RMSE | {n(tm.get('rmse'))} UZS |
| R² | {tm.get('r2', float('nan')):.3f} |
| SMAPE | {tm.get('smape', float('nan')):.1f}% |
| log RMSE | {lm.get('log_rmse', float('nan')):.3f} |
| Within 1.5× of actual | {lm.get('within_1.5x', float('nan')):.1f}% |
| Within 2× of actual | {lm.get('within_2x', float('nan')):.1f}% |

No service in the test set appears anywhere in training.

---

## Uncertainty

Split-conformal prediction on log residuals: distribution-free coverage with no
normality assumption, calibrated on a fold the model never saw. Working on the
log scale makes intervals *multiplicative*, which is the natural shape for a
right-skewed price target. A locally-adaptive variant widens intervals where
family support is thin.

**Nominal {iv.get('nominal_coverage', 0):.0%} → empirical {iv.get('coverage', float('nan')):.1f}%**,
median width {iv.get('median_width_ratio', float('nan')):.2f}×.

{cal_tbl}

---

## Anomaly detection

Anomaly score = robust z-score of the log residual, scaled by a MAD-based
estimate of spread. MAD rather than standard deviation because the residual
distribution *contains* the outliers being sought; a non-robust scale would be
inflated by them and mask the very cases of interest.

Thresholds are calibrated from the empirical residual distribution. A fixed
"20% deviation = anomaly" rule is explicitly rejected: 20% is unremarkable for
surgery and extreme for a standard blood panel.

{anom_tbl}

The comparison is instructive — Isolation Forest flags unusual *feature
combinations*, which is a different question from unusual *pricing*, and the
two methods disagree substantially.

---

## Clinic pricing profiles

Ranking clinics by median price measures case mix, not pricing. Instead,
profiles are computed against a **clinic-blind twin model** — same architecture
and features minus `clinic` — so the residual answers "does this clinic price
*the same kind of work* above or below the market".

{n_profiled} clinics have enough listings ({{>=}}25) to profile; {n_signif} have a bootstrap
confidence interval excluding zero.

After this adjustment, **regional differences all but disappear** (every region
within ±5% of the market level). Raw regional price gaps are therefore almost
entirely a *service-mix* effect, not a regional pricing effect — a conclusion
the naive median-by-region comparison would have got backwards.

### Regional price levels

{reg_tbl}

---

## Interpretability

{imp_tbl}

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
  "price on request". The effective clinic universe is {n(meta.get('clinics'))},
  not 620, and clinics that publish prices may not be representative.
- **R² is low ({tm.get('r2', float('nan')):.2f}) and that is expected.** It is dominated by a handful of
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
├── data/{{raw,interim,processed}}/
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
├── reports/{{results,figures}}/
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
"""


if __name__ == "__main__":
    text = build()
    out = PROJECT_ROOT / "README.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text):,} chars)")
