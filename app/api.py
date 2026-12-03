"""FastAPI inference service.

    uvicorn app.api:app --host 0.0.0.0 --port 8000

Shared backend for the Telegram bot, the Telegram Mini App and the landing
page. The model is loaded once at startup; requests never trigger training.

Endpoints
---------
``GET  /health``              liveness and loaded-model summary
``GET  /meta``                regions, categories, model metadata
``GET  /services/search``     vocabulary autocomplete
``POST /estimate``            expected price + conformal range
``POST /check``               deviation and anomaly assessment
``GET  /market/summary``      aggregate statistics for the explorer
``GET  /market/clinics``      clinic pricing profiles
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    get_logger,
    read_json,
)
from src.models.inference import PriceIntelligence

log = get_logger("api")

app = FastAPI(
    title="Healthcare Price Intelligence API",
    version="1.0.0",
    description="Expected prices, market ranges and statistical anomaly scores "
                "for Uzbek healthcare services.",
)

# The Mini App is served from Telegram's webview origin, so cross-origin reads
# must be permitted. Only read-only endpoints exist, and no user data is stored.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent / "web"


@lru_cache(maxsize=1)
def engine() -> PriceIntelligence:
    return PriceIntelligence()


@lru_cache(maxsize=1)
def reference() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "reference_data.parquet")


@lru_cache(maxsize=1)
def metadata() -> dict:
    p = MODELS_DIR / "metadata.json"
    return read_json(p) if p.exists() else {}


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class EstimateRequest(BaseModel):
    service: str = Field(..., min_length=2, max_length=300,
                         examples=["УЗИ щитовидной железы"])
    region: str = Field("г. Ташкент", max_length=100)
    clinic: str | None = Field(None, max_length=200)
    category: str | None = Field(None, max_length=120)


class CheckRequest(EstimateRequest):
    actual_price: float = Field(..., gt=0, le=1e10, examples=[950000])


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health")
def health() -> dict:
    m = metadata()
    return {
        "status": "ok",
        "model": m.get("model_name"),
        "rows": m.get("rows_total"),
        "clinics": m.get("clinics"),
    }


@app.get("/meta")
def meta() -> dict:
    e = engine()
    m = metadata()
    return {
        "regions": e.regions,
        "categories": e.categories,
        "n_clinics": len(e.clinics),
        "model": {
            "name": m.get("model_name"),
            "target": m.get("target"),
            "test_mae": m.get("test_metrics", {}).get("mae"),
            "test_median_ae": m.get("test_metrics", {}).get("median_ae"),
            "test_r2": m.get("test_metrics", {}).get("r2"),
            "interval_nominal": m.get("interval", {}).get("nominal_coverage"),
            "interval_empirical": m.get("interval", {}).get("coverage"),
        },
        "rows": m.get("rows_total"),
        "disclaimer": (
            "Estimates describe published price lists and indicate statistical "
            "unusualness only. They are not medical or financial advice and do not "
            "assess whether a price is fair."
        ),
    }


@app.get("/services/search")
def search_services(q: str = Query(..., min_length=2), limit: int = 12) -> dict:
    return {"query": q, "results": engine().search_services(q, limit=min(limit, 30))}


@app.post("/estimate")
def estimate(req: EstimateRequest) -> dict:
    try:
        return engine().estimate(
            req.service, req.region, req.clinic, req.category).to_dict()
    except Exception as exc:  # pragma: no cover
        log.exception("estimate failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/check")
def check(req: CheckRequest) -> dict:
    try:
        return engine().check(
            req.service, req.region, req.actual_price, req.clinic,
            req.category).to_dict()
    except Exception as exc:  # pragma: no cover
        log.exception("check failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/market/summary")
def market_summary() -> dict:
    ref = reference()
    by_region = (ref.groupby("region")
                 .agg(listings=("price", "size"), clinics=("clinic", "nunique"),
                      median=("price", "median"))
                 .sort_values("listings", ascending=False).reset_index())
    by_region["share_pct"] = (
        by_region["listings"] / by_region["listings"].sum() * 100).round(1)
    by_category = (ref.groupby("category")
                   .agg(listings=("price", "size"), median=("price", "median"))
                   .sort_values("listings", ascending=False).head(20).reset_index())
    return {
        "total_listings": int(len(ref)),
        "price_quantiles": {
            str(q): float(ref["price"].quantile(q))
            for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        "by_region": by_region.to_dict("records"),
        "by_category": by_category.to_dict("records"),
        "coverage_note": (
            "Coverage is concentrated in Tashkent; regional figures outside it "
            "rest on small samples."
        ),
    }


@app.get("/market/clinics")
def market_clinics(limit: int = 50) -> dict:
    path = RESULTS_DIR / "clinic_profiles.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="clinic profiles not generated")
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"].head(limit)
    return {
        "clinics": df.to_dict("records"),
        "method": (
            "Premium is the median log residual against a clinic-blind model that "
            "predicts price from service, category and region only. It is a pricing "
            "profile adjusted for service mix, not a quality or fairness ranking."
        ),
    }


# --------------------------------------------------------------------------- #
# Static front-ends (landing page and Telegram Mini App)
# --------------------------------------------------------------------------- #

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def landing() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/miniapp")
    def miniapp() -> FileResponse:
        return FileResponse(WEB_DIR / "miniapp.html")
