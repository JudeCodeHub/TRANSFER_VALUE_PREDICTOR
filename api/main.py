"""FastAPI prediction service."""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tvp.features import build_features
from tvp.players import get_player, load_players, search_players
from tvp.predict import load_model, predict


class PlayerInput(BaseModel):
    player_id: str | None = None
    player_name: str = "Unknown"
    position: str = "unknown"
    date_of_birth: str = "2000-01-01"
    club: str = "unknown"
    league: str = "premier_league"
    valuation_date: str = "2026-01-01"
    market_value_eur: float = Field(default=0, ge=0)
    contract_end: str | None = None
    minutes: float = Field(default=0, ge=0)
    goals: float = Field(default=0, ge=0)
    assists: float = Field(default=0, ge=0)


class PredictionResponse(BaseModel):
    value_eur: float
    low_eur: float | None = None
    high_eur: float | None = None
    reasons: list[dict[str, Any]] = []


def _load_optional_artifacts() -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    try:
        artifacts = load_model()
    except (FileNotFoundError, ValueError):
        artifacts = None
    try:
        players = load_players()
    except FileNotFoundError:
        players = None
    return artifacts, players


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifacts, app.state.players = _load_optional_artifacts()
    yield


app = FastAPI(
    title="Transfer Value Predictor API",
    version="0.1.0",
    description="Estimate Premier League player market value with a range and explanations.",
    lifespan=lifespan,
)
logger = logging.getLogger("tvp.api")
request_counts: dict[str, list[float]] = {}
origins = [
    origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_and_rate_limit(request: Request, call_next):
    """Log request timing and limit prediction traffic in-process."""
    started = time.perf_counter()
    if request.url.path.startswith("/v1/predict") or request.url.path == "/v1/explain":
        now = time.time()
        client_host = request.client.host if request.client else "unknown"
        history = [stamp for stamp in request_counts.get(client_host, []) if now - stamp < 60]
        if len(history) >= 60:
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
        history.append(now)
        request_counts[client_host] = history
    response = await call_next(request)
    logger.info(
        "%s %s %s %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        time.perf_counter() - started,
    )
    return response


def _require_artifacts(request: Request) -> dict[str, Any]:
    artifacts = getattr(request.app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return artifacts


def _features(payload: PlayerInput) -> pd.DataFrame:
    return build_features(pd.DataFrame([payload.model_dump()]))


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", tags=["system"])
def ready(request: Request) -> dict[str, bool]:
    return {"ready": getattr(request.app.state, "artifacts", None) is not None}


@app.post("/v1/predict", response_model=PredictionResponse, tags=["prediction"])
def predict_one(payload: PlayerInput, request: Request) -> dict[str, Any]:
    artifacts = _require_artifacts(request)
    return predict(artifacts, _features(payload))


@app.post("/v1/predict/batch", response_model=list[PredictionResponse], tags=["prediction"])
def predict_batch(payload: list[PlayerInput], request: Request) -> list[dict[str, Any]]:
    if len(payload) > 100:
        raise HTTPException(status_code=422, detail="Batch size cannot exceed 100")
    artifacts = _require_artifacts(request)
    return [predict(artifacts, _features(item)) for item in payload]


@app.post("/v1/explain", tags=["prediction"])
def explain(payload: PlayerInput, request: Request) -> dict[str, Any]:
    artifacts = _require_artifacts(request)
    return predict(artifacts, _features(payload), include_reasons=True)


@app.get("/v1/players", tags=["players"])
def players(
    request: Request, q: str = Query(min_length=1), limit: int = Query(default=10, le=50)
) -> list[dict[str, Any]]:
    frame = getattr(request.app.state, "players", None)
    if frame is None:
        raise HTTPException(status_code=503, detail="Player store is not ready")
    return search_players(frame, q, limit).to_dict(orient="records")


@app.get("/v1/players/{player_id}", tags=["players"])
def player(player_id: str, request: Request) -> dict[str, Any]:
    frame = getattr(request.app.state, "players", None)
    if frame is None:
        raise HTTPException(status_code=503, detail="Player store is not ready")
    try:
        return get_player(frame, player_id).to_dict()
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/v1/model", tags=["system"])
def model_info(request: Request) -> dict[str, Any]:
    artifacts = _require_artifacts(request)
    return artifacts["metadata"]
