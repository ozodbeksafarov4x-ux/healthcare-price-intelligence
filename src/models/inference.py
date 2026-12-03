"""Production inference: load saved artifacts and answer the three questions.

The application never retrains. Everything needed at serving time is loaded
from ``models/`` once and reused:

``final_model.joblib``      fitted transformer + estimator
``clinic_blind_model.joblib`` clinic-agnostic reference model (for profiles)
``conformal.json``          calibrated interval widths
``anomaly.json``            calibrated residual centre/scale and thresholds
``feature_config.json``     the exact feature space the model was trained on
``reference_data.parquet``  service vocabulary and support counts for lookups

The two public entry points mirror the application's two core screens:
:meth:`PriceIntelligence.estimate` (what should this cost?) and
:meth:`PriceIntelligence.check` (is this listed price unusual?).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly.detect import ResidualAnomalyDetector, deviation_summary
from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    get_logger,
    read_json,
)
from src.matching.normalize import (
    assign_family,
    canonicalize,
    extract_attributes,
)
from src.models.conformal import SplitConformal

log = get_logger(__name__)


@dataclass
class PriceEstimate:
    """Result of a price estimation request."""

    service_query: str
    service_canonical: str
    service_family: str
    region: str
    clinic: str | None
    expected_price: float
    range_low: float
    range_high: float
    comparable_observations: int
    market_median: float | None
    market_p25: float | None
    market_p75: float | None
    confidence: str
    interval_level: float
    #: Which comparison set the market figures came from — "service",
    #: "family", either optionally "+region". The interface states this,
    #: because "39 comparable listings" means something different when the 39
    #: are nationwide rather than in the region the user picked.
    comparable_level: str = "service"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PriceCheck:
    """Result of checking an actual price against the model's expectation."""

    estimate: PriceEstimate
    actual_price: float
    pct_deviation: float
    ratio: float
    anomaly_score: float
    assessment: str
    interpretation: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["estimate"] = self.estimate.to_dict()
        return d


#: Deliberately non-judgemental phrasing. The model detects statistical
#: unusualness relative to comparable listings; it cannot judge fairness.
_ASSESSMENT_TEXT = {
    "typical": "This price is in line with comparable observations in the dataset.",
    "somewhat_unusual": (
        "This price is somewhat higher or lower than comparable observations. "
        "Differences of this size are common and often have ordinary explanations."
    ),
    "unusual": (
        "This price is statistically unusual relative to comparable observations. "
        "That is not evidence of mispricing: equipment, specialist experience, "
        "case complexity and bundled services are not captured by this dataset."
    ),
    "highly_unusual": (
        "This price is far from comparable observations in the dataset. "
        "It is worth verifying what the price includes. This is a statistical "
        "observation, not a judgement about the provider."
    ),
}


#: Columns the serving layer needs from the modelling frame.
REFERENCE_COLUMNS = [
    "service_canonical", "service_canonical_id", "service_family", "category",
    "group", "region", "clinic", "price", "service_raw",
]


#: Committed demo sample, used when the full local data is unavailable.
DEMO_REFERENCE = PROJECT_ROOT / "data" / "demo" / "reference_sample.parquet"


def load_reference_data() -> tuple[pd.DataFrame, str]:
    """Load the serving lookup table, in descending order of completeness.

    1. ``data/processed/reference_data.parquet`` — written by ``train.py``.
    2. ``data/processed/modeling_dataset.parquet`` — rebuilt on demand. The
       table is a pure projection of the modelling frame and needs no training,
       so a checkout that has only run the cleaning and normalization pipelines
       still starts, instead of failing with a ``FileNotFoundError`` that gives
       no hint about which script to run.
    3. ``data/demo/reference_sample.parquet`` — the committed sample. This is
       what a public deployment uses, since the full scrape is not
       redistributed.

    Returns the frame and a label identifying which source was used, so the
    interface can say so rather than silently presenting sampled statistics as
    complete ones.
    """
    path = PROCESSED_DIR / "reference_data.parquet"
    if path.exists():
        return pd.read_parquet(path), "full"

    source = PROCESSED_DIR / "modeling_dataset.parquet"
    if source.exists():
        log.info("%s missing; rebuilding it from %s", path.name, source.name)
        df = pd.read_parquet(source)
        df = df[df["usable_for_primary_model"].fillna(False).astype(bool)]
        ref = df[REFERENCE_COLUMNS].reset_index(drop=True)
        try:
            ref.to_parquet(path, index=False)
            log.info("cached %s (%d rows)", path.name, len(ref))
        except OSError as exc:  # read-only checkout; serving still works
            log.warning("could not cache %s: %s", path.name, exc)
        return ref, "full"

    if DEMO_REFERENCE.exists():
        log.info("using committed demo sample (%s)", DEMO_REFERENCE.name)
        return pd.read_parquet(DEMO_REFERENCE), "demo"

    raise FileNotFoundError(
        f"No reference data found. Looked for:\n"
        f"  {path}\n  {source}\n  {DEMO_REFERENCE}\n\n"
        "Run the pipeline first:\n"
        "    python setup_data.py\n"
        "    python -m src.cleaning.pipeline\n"
        "    python -m src.matching.pipeline"
    )


class PriceIntelligence:
    """Loads persisted artifacts and serves estimates, ranges and anomaly scores."""

    def __init__(self, models_dir: Path | None = None) -> None:
        import joblib

        d = Path(models_dir or MODELS_DIR)
        self.model = joblib.load(d / "final_model.joblib")
        self.conformal = SplitConformal.from_dict(read_json(d / "conformal.json"))
        self.anomaly = ResidualAnomalyDetector.from_dict(
            read_json(d / "anomaly.json"))
        self.feature_config = read_json(d / "feature_config.json")
        self.metadata = read_json(d / "metadata.json")

        ref, source = load_reference_data()
        self.reference = ref
        #: "full" or "demo" — the interface surfaces this so sampled
        #: statistics are never presented as complete ones.
        self.reference_source = source
        self._support = ref.groupby("service_canonical_id").size()
        self._service_index = (
            ref[["service_canonical", "service_canonical_id", "service_family",
                 "category"]].drop_duplicates("service_canonical")
            .reset_index(drop=True)
        )
        # The canonical form is a matching key ("оак"), not something to show a
        # user. Keep the *most frequently published* raw name per canonical so
        # the interface can display what clinics actually write. The mode, not
        # the first row: the first row is whichever clinic happened to sort
        # first, which is arbitrary and often the ugliest variant.
        self._support_by_name = ref.groupby("service_canonical").size()
        self._published_name = (
            ref.groupby("service_canonical")["service_raw"]
            .agg(lambda s: s.value_counts().idxmax())
            .to_dict()
        )
        log.info("inference ready: %s, %d reference rows (%s)",
                 self.metadata.get("model_name"), len(ref), source)

    # ------------------------------------------------------------------ #
    # Query construction
    # ------------------------------------------------------------------ #

    def _resolve_service(self, text: str, category: str | None) -> dict:
        """Map free-text input onto the canonical vocabulary.

        An exact canonical hit reuses the known id (and therefore the known
        support count). Otherwise the query is treated as a genuinely new
        service: the model still prices it from text, but the reported
        confidence reflects the absence of direct observations.
        """
        canon = canonicalize(text) or ""
        row = self._service_index[self._service_index["service_canonical"] == canon]
        if len(row):
            r = row.iloc[0]
            return {
                "service_canonical": canon,
                "service_canonical_id": r["service_canonical_id"],
                "service_family": r["service_family"],
                "category": category or r["category"],
                "matched": True,
            }
        fam = assign_family(canon, category)
        return {
            "service_canonical": canon,
            "service_canonical_id": f"unseen::{canon[:40]}",
            "service_family": fam,
            "category": category or self._guess_category(fam),
            "matched": False,
        }

    def _guess_category(self, family: str) -> str:
        sub = self.reference[self.reference["service_family"] == family]
        if len(sub):
            return sub["category"].mode().iloc[0]
        return self.reference["category"].mode().iloc[0]

    def _build_row(
        self, resolved: dict, region: str, clinic: str | None, group: str | None = None
    ) -> pd.DataFrame:
        canon = resolved["service_canonical"]
        row = pd.DataFrame([{
            "service_canonical": canon,
            "service_canonical_id": resolved["service_canonical_id"],
            "service_family": resolved["service_family"],
            "category": resolved["category"],
            "region": region,
            "clinic": clinic or "__unknown__",
            "group": group or self._modal("group"),
        }])
        attrs = extract_attributes(row["service_canonical"])
        return pd.concat([row, attrs], axis=1)

    def _modal(self, col: str) -> str:
        return self.reference[col].mode().iloc[0]

    # ------------------------------------------------------------------ #
    # Market statistics
    # ------------------------------------------------------------------ #

    def _market_stats(self, resolved: dict, region: str | None) -> dict:
        """Empirical price distribution of comparable listings.

        Falls back from exact service to family so that a sparse service still
        gets a defensible comparison set, and always reports which level the
        numbers came from.
        """
        ref = self.reference
        exact = ref[ref["service_canonical_id"] == resolved["service_canonical_id"]]
        level = "service"
        if len(exact) < 5:
            exact = ref[ref["service_family"] == resolved["service_family"]]
            level = "family"
        if region and len(exact[exact["region"] == region]) >= 5:
            exact = exact[exact["region"] == region]
            level += "+region"
        if not len(exact):
            return {"n": 0, "median": None, "p25": None, "p75": None, "level": "none"}
        p = exact["price"]
        return {
            "n": int(len(exact)),
            "median": float(p.median()),
            "p25": float(p.quantile(0.25)),
            "p75": float(p.quantile(0.75)),
            "level": level,
        }

    @staticmethod
    def _confidence(n_comparable: int, matched: bool) -> str:
        """Report how much evidence stands behind an estimate.

        This is what stops the application from presenting a confident-looking
        number for a service it has effectively never seen.
        """
        if matched and n_comparable >= 20:
            return "high"
        if n_comparable >= 8:
            return "medium"
        if n_comparable >= 1:
            return "low"
        return "very_low"

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def estimate(
        self,
        service: str,
        region: str,
        clinic: str | None = None,
        category: str | None = None,
    ) -> PriceEstimate:
        """Estimate the expected price and a calibrated market range."""
        resolved = self._resolve_service(service, category)
        X = self._build_row(resolved, region, clinic)

        pred_log = float(self.model.predict_log(X)[0])
        expected = float(np.expm1(pred_log))

        support = float(self._support.get(resolved["service_canonical_id"], 0))
        difficulty = np.array([1.0 / np.log1p(1.0 + support)])
        lo, hi = self.conformal.interval(np.array([pred_log]), difficulty=difficulty)

        stats = self._market_stats(resolved, region)
        return PriceEstimate(
            service_query=service,
            service_canonical=resolved["service_canonical"],
            service_family=resolved["service_family"],
            region=region,
            clinic=clinic,
            expected_price=expected,
            range_low=float(lo[0]),
            range_high=float(hi[0]),
            comparable_observations=stats["n"],
            market_median=stats["median"],
            market_p25=stats["p25"],
            market_p75=stats["p75"],
            confidence=self._confidence(stats["n"], resolved["matched"]),
            interval_level=1 - self.conformal.alpha,
            comparable_level=stats["level"],
        )

    def check(
        self,
        service: str,
        region: str,
        actual_price: float,
        clinic: str | None = None,
        category: str | None = None,
    ) -> PriceCheck:
        """Compare a listed price against the model's expectation."""
        est = self.estimate(service, region, clinic, category)
        pred_log = np.log1p(est.expected_price)
        z = float(self.anomaly.score(np.array([actual_price]), np.array([pred_log]))[0])
        label = str(self.anomaly.label(np.array([z]))[0])
        dev = deviation_summary(actual_price, est.expected_price)
        return PriceCheck(
            estimate=est,
            actual_price=float(actual_price),
            pct_deviation=dev["pct_deviation"],
            ratio=dev["ratio"],
            anomaly_score=z,
            assessment=label,
            interpretation=_ASSESSMENT_TEXT[label],
        )

    def search_services(
        self, query: str, limit: int = 15, *, with_stats: bool = False
    ) -> list:
        """Multilingual fuzzy search over the service vocabulary.

        The query is first expanded through :func:`src.i18n.expand_query`, so an
        English or Uzbek query (``mri brain``, ``qon tahlili``) is matched
        against the Russian names the clinics actually publish. Each variant is
        scored separately and the best score per service is kept, so adding
        variants can only improve recall, never degrade an already-good match.

        Results are ordered by match quality, then by how many listings support
        the service — a well-observed service is more useful to offer than an
        equally-similar one seen once.
        """
        from rapidfuzz import fuzz, process

        from src.i18n import expand_query

        variants = [canonicalize(v) or v for v in expand_query(query)]
        if not variants:
            return []

        # Fragmentary vocabulary entries ("m", "фл") are never useful
        # suggestions; they only crowd out the real service they came from.
        # Length alone is the wrong test, though — it also throws away "оак",
        # "оам", "экг", "алт": the most-searched services in the whole dataset
        # happen to be the ones normalization abbreviates. A short name earns
        # its place by being well observed, which a fragment never is.
        sup = self._support_by_name
        names = [
            n for n in self._service_index["service_canonical"].tolist()
            if isinstance(n, str)
            and (len(n) >= 6 or (len(n) >= 3 and int(sup.get(n, 0)) >= 8))
        ]

        best: dict[str, float] = {}
        for i, variant in enumerate(variants):
            # Later variants are looser interpretations of the query, so they
            # are discounted rather than allowed to outrank a direct match.
            penalty = 0 if i == 0 else 4 + i
            for name, score, _ in process.extract(
                variant, names, scorer=fuzz.WRatio, limit=limit * 4
            ):
                adjusted = score - penalty
                if adjusted > best.get(name, -1):
                    best[name] = adjusted

        support = self._support
        ids = self._service_index.set_index("service_canonical")

        def rank(item: tuple[str, float]) -> tuple:
            """Order by score *band*, then by how well-observed the service is.

            Scores are bucketed rather than compared exactly because WRatio
            rewards short strings: bare "узи" scores 100 against "ultrasound
            thyroid" while "узи щитовидной железы" scores ~90, even though the
            second is obviously the better suggestion. Banding makes those a
            tie, and support count then breaks it toward the service a user is
            actually likely to want — 87 listings beats 6.
            """
            name, score = item
            try:
                n = float(support.get(ids.loc[name, "service_canonical_id"], 0))
            except Exception:
                n = 0.0
            return (-int(score // 5), -n, len(name))

        ordered = [(n, s) for n, s in sorted(best.items(), key=rank)
                   if s >= 55][:limit]
        if not with_stats:
            return [name for name, _ in ordered]

        out = []
        for name, score in ordered:
            rows = self.reference[self.reference["service_canonical"] == name]
            out.append({
                "service": name,
                "score": float(score),
                "n": int(len(rows)),
                "median": float(rows["price"].median()) if len(rows) else None,
                "example": self.published_name(name),
            })
        return out

    def published_name(self, canonical: str) -> str:
        """The raw service name clinics publish most often for ``canonical``.

        The canonical form is deliberately lossy — normalization folds
        ``Общий анализ крови`` to ``оак`` — so it must never reach a user as a
        label. This returns the actual published wording; falls back to the
        canonical form only when the service is not in the reference data.
        """
        return self._published_name.get(canonical, canonical)

    @property
    def regions(self) -> list[str]:
        return sorted(self.reference["region"].dropna().unique().tolist())

    @property
    def clinics(self) -> list[str]:
        return sorted(self.reference["clinic"].dropna().unique().tolist())

    @property
    def categories(self) -> list[str]:
        return sorted(self.reference["category"].dropna().unique().tolist())

    def clinics_in(self, region: str | None = None,
                   service_canonical: str | None = None
                   ) -> tuple[list[str], dict[str, float]]:
        """Clinics a user can meaningfully pick, given the region and service.

        Offering the whole 319-clinic list for every region was wrong on its
        face: a Tashkent clinic cannot price a service in Samarkand, and asking
        the model for that combination produces an estimate for a pairing that
        does not exist. The list is therefore restricted to clinics with
        listings in the selected region.

        The second return value maps clinic name to that clinic's own listed
        price for the service, where it publishes one — so the interface can
        show which clinics actually offer it, and at what price, instead of
        making the user guess.
        """
        ref = self.reference
        if region:
            ref = ref[ref["region"] == region]
        names = sorted(ref["clinic"].dropna().unique().tolist())
        prices: dict[str, float] = {}
        if service_canonical:
            sub = ref[ref["service_canonical"] == service_canonical]
            if len(sub):
                prices = (sub.groupby("clinic")["price"].median()
                          .astype(float).to_dict())
        return names, prices

    def listings_for(self, service_canonical: str, region: str | None = None,
                     service_family: str | None = None) -> pd.DataFrame:
        """Published listings for a service: clinic, region, name, price.

        Falls back from the exact service to its family, and from the selected
        region to the whole country, rather than showing nothing — but the
        caller is told which of those happened so the table is never presented
        as something narrower than it is.
        """
        ref = self.reference
        exact = ref[ref["service_canonical"] == service_canonical]
        scope = "service"
        rows = exact
        if len(exact) < 3 and service_family:
            rows = ref[ref["service_family"] == service_family]
            scope = "family"
        if region:
            in_region = rows[rows["region"] == region]
            if len(in_region) >= 3:
                rows = in_region
            else:
                scope += "_national"
        out = rows[["clinic", "region", "service_raw", "price"]].sort_values("price")
        out.attrs["scope"] = scope
        return out
