"""
Inference with the exported model. Standard library only, so the API and CLI need no ML stack.

The model is a TF-IDF + logistic regression classifier exported to JSON
(`{"features": {name: [idf, weight]}, "intercept": ..., "threshold": ...}`).
Scoring a text:

    count each known feature -> tf = 1 + ln(count) -> x = tf * idf -> x /= ||x||
    z = intercept + sum(x * weight) -> p(positive) = sigmoid(z)

Because the model is linear, z splits exactly into per-feature terms, which are summed back onto
the words they came from: that is the explanation shown in the API and the web demo.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .text import token_features, tokenize

DEFAULT_MODEL = Path(__file__).parent / "model.json"


@dataclass(frozen=True)
class Prediction:
    label: str  # "positive" | "negative"
    positive_probability: float
    confident: bool  # False when the probability is within `margin` of the threshold
    tokens: list[str] = field(default_factory=list)
    token_scores: list[float] = field(default_factory=list)  # contribution of each token to the logit

    def top_tokens(self, k: int = 5) -> list[tuple[str, float]]:
        ranked = sorted(zip(self.tokens, self.token_scores, strict=True), key=lambda t: abs(t[1]), reverse=True)
        return [(tok, round(score, 4)) for tok, score in ranked[:k] if score != 0]


class Model:
    def __init__(self, spec: dict, path: Path | None = None) -> None:
        if spec.get("format") != "trsent-linear/1":
            raise ValueError(f"unsupported model format: {spec.get('format')!r}")
        self.spec = spec
        self.features: dict[str, tuple[float, float]] = {k: (v[0], v[1]) for k, v in spec["features"].items()}
        self.intercept: float = spec["intercept"]
        self.threshold: float = spec["threshold"]
        self.margin: float = spec.get("margin", 0.15)
        self.path = path

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL) -> Model:
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")), path)

    def logit(self, text: str) -> tuple[float, list[str], list[float]]:
        tokens = tokenize(text)
        occurrences: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for name, first, last in token_features(tokens):
            if name in self.features:
                occurrences[name].append((first, last))

        counts = Counter({name: len(spans) for name, spans in occurrences.items()})
        x = {name: (1 + math.log(c)) * self.features[name][0] for name, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in x.values())) or 1.0

        z = self.intercept
        token_scores = [0.0] * len(tokens)
        for name, spans in occurrences.items():
            term = x[name] / norm * self.features[name][1]
            z += term
            share = term / len(spans)  # a repeated feature's term is shared by its occurrences
            for first, last in spans:
                width = last - first + 1  # a bigram gives half to each word
                for i in range(first, last + 1):
                    token_scores[i] += share / width
        return z, tokens, token_scores

    def predict(self, text: str) -> Prediction:
        z, tokens, scores = self.logit(text)
        p = 1 / (1 + math.exp(-z)) if z > -700 else 0.0
        return Prediction(
            label="positive" if p >= self.threshold else "negative",
            positive_probability=p,
            confident=abs(p - self.threshold) >= self.margin,
            tokens=tokens,
            token_scores=scores,
        )
