"""HTTP API (needs the `api` extra). The web demo is served from / when the `web/` folder is present."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .model import DEFAULT_MODEL, Model

model = Model.load(os.environ.get("TRSENT_MODEL", DEFAULT_MODEL))
app = FastAPI(title="trsent", version=__version__, description="Turkish sentiment analysis with explanations.")


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000, examples=["Ürün güzel ama kargo çok geç geldi"])


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)


class TokenScore(BaseModel):
    token: str
    score: float


class PredictionOut(BaseModel):
    label: str
    positive_probability: float
    confident: bool
    tokens: list[TokenScore]


def _out(text: str) -> PredictionOut:
    p = model.predict(text[:5000])
    return PredictionOut(
        label=p.label,
        positive_probability=round(p.positive_probability, 4),
        confident=p.confident,
        tokens=[TokenScore(token=t, score=round(s, 4)) for t, s in zip(p.tokens, p.token_scores, strict=True)],
    )


@app.post("/predict")
def predict(body: TextIn) -> PredictionOut:
    return _out(body.text)


@app.post("/predict/batch")
def predict_batch(body: BatchIn) -> list[PredictionOut]:
    return [_out(t) for t in body.texts]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "model": model.spec.get("config"), "threshold": model.threshold}


@app.get("/model.json", include_in_schema=False)
def model_file() -> FileResponse:
    return FileResponse(model.path, media_type="application/json")


# The browser demo, when running from a source checkout.
WEB = Path(os.environ.get("TRSENT_WEB", Path(__file__).resolve().parents[2] / "web"))
if WEB.is_dir():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
