"""
Training and evaluation (needs the `train` extra: scikit-learn, numpy).

1. Count every feature on the training split once (min_df=3).
2. For each configuration (feature families, vocabulary size, C): keep the K most frequent columns,
   apply sublinear TF-IDF, fit a class-balanced logistic regression, score macro-F1 on validation.
3. Tune the decision threshold of the best model on validation, then report on the test split once.
4. Export the model to JSON for the stdlib runtime and the browser, and check it scores like scikit-learn.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import __version__
from .data import URL, Example
from .model import Model
from .text import analyze

FAMILIES = {
    "unigrams": ("w:",),
    "words (uni+bigrams)": ("w:", "b:"),
    "words + char 3-5": ("w:", "b:", "c:"),
}


@dataclass
class Fitted:
    family: str
    k: int
    c: float
    columns: np.ndarray
    tfidf: TfidfTransformer
    clf: LogisticRegression
    val_macro_f1: float


def _fit(x_train, y_train, columns, c):
    tfidf = TfidfTransformer(sublinear_tf=True)
    xt = tfidf.fit_transform(x_train[:, columns])
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="liblinear")
    clf.fit(xt, y_train)
    return tfidf, clf


def _proba(fitted: Fitted, x) -> np.ndarray:
    return fitted.clf.predict_proba(fitted.tfidf.transform(x[:, fitted.columns]))[:, 1]


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "n": len(y),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "negative": {
            "precision": round(float(prec[0]), 4),
            "recall": round(float(rec[0]), 4),
            "f1": round(float(f1[0]), 4),
        },
        "positive": {
            "precision": round(float(prec[1]), 4),
            "recall": round(float(rec[1]), 4),
            "f1": round(float(f1[1]), 4),
        },
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        # Average precision for finding negatives, the minority class a support team would act on.
        "negative_pr_auc": round(float(average_precision_score(1 - y, 1 - p)), 4),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y, (p >= t).astype(int), average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def train(
    examples: list[Example],
    out: Path,
    report: Path | None = None,
    ks: tuple[int, ...] = (25_000, 50_000, 100_000),
    cs: tuple[float, ...] = (1.0, 4.0, 16.0),
    log=print,
) -> dict:
    by_split = {s: [e for e in examples if e.split == s] for s in ("train", "val", "test")}
    y = {s: np.array([e.label for e in rows]) for s, rows in by_split.items()}
    log(" ".join(f"{s}={len(r)} (neg {int((y[s] == 0).sum())})" for s, r in by_split.items()))

    t0 = time.perf_counter()
    counter = CountVectorizer(analyzer=analyze, min_df=3, dtype=np.float64)
    x = {"train": counter.fit_transform([e.text for e in by_split["train"]])}
    for s in ("val", "test"):
        x[s] = counter.transform([e.text for e in by_split[s]])
    names = counter.get_feature_names_out()
    freq = np.asarray(x["train"].sum(axis=0)).ravel()
    log(f"vectorised {len(names):,} features in {time.perf_counter() - t0:.0f}s")

    runs: list[dict] = []
    best: Fitted | None = None
    baseline_p = np.full(len(y["val"]), float(y["train"].mean()))
    runs.append(
        {
            "model": "majority class",
            "k": 0,
            "C": None,
            "val_macro_f1": round(float(f1_score(y["val"], (baseline_p >= 0.5).astype(int), average="macro")), 4),
        }
    )
    for family, prefixes in FAMILIES.items():
        family_cols = np.flatnonzero([str(n).startswith(prefixes) for n in names])
        for k in ks:
            cols = family_cols[np.argsort(-freq[family_cols], kind="stable")[:k]]
            for c in cs:
                tfidf, clf = _fit(x["train"], y["train"], cols, c)
                fitted = Fitted(family, len(cols), c, cols, tfidf, clf, 0.0)
                fitted.val_macro_f1 = float(
                    f1_score(y["val"], (_proba(fitted, x["val"]) >= 0.5).astype(int), average="macro")
                )
                runs.append({"model": family, "k": len(cols), "C": c, "val_macro_f1": round(fitted.val_macro_f1, 4)})
                log(f"  {family:22} k={len(cols):>7,} C={c:<5} val macro-F1 {fitted.val_macro_f1:.4f}")
                if best is None or fitted.val_macro_f1 > best.val_macro_f1 + 1e-4:
                    best = fitted
            if len(family_cols) <= k:
                break  # the family has fewer features than k; larger k changes nothing
    assert best is not None

    p_val = _proba(best, x["val"])
    threshold = best_threshold(y["val"], p_val)
    p_test = _proba(best, x["test"])
    result = {
        "chosen": {"model": best.family, "k": best.k, "C": best.c, "threshold": threshold},
        "validation": metrics(y["val"], p_val, threshold),
        "test": metrics(y["test"], p_test, threshold),
        "test_at_0.5": metrics(y["test"], p_test, 0.5),
        "runs": runs,
    }
    log(
        f"best: {best.family} k={best.k} C={best.c} threshold={threshold} -> test macro-F1 {result['test']['macro_f1']}"
    )

    spec = export(best, names, threshold, result)
    # Guard: the exported JSON (rounded to 6 significant digits) must score like scikit-learn.
    runtime = Model(spec)
    sample = range(min(2000, len(by_split["test"])))
    diff = max(
        (abs(runtime.predict(by_split["test"][i].text).positive_probability - p_test[i]) for i in sample), default=0.0
    )
    if diff > 1e-4:
        raise RuntimeError(f"exported model disagrees with scikit-learn by {diff:.2e}")
    result["export_max_abs_diff"] = float(f"{diff:.2e}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if report:
        errors = error_examples(by_split["test"], y["test"], p_test, threshold)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({**result, "errors": errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def export(fitted: Fitted, names: np.ndarray, threshold: float, result: dict) -> dict:
    idf = fitted.tfidf.idf_
    coef = fitted.clf.coef_[0]
    features = {
        str(names[col]): [float(f"{idf[i]:.6g}"), float(f"{coef[i]:.6g}")] for i, col in enumerate(fitted.columns)
    }
    return {
        "format": "trsent-linear/1",
        "version": __version__,
        "created": datetime.now(UTC).strftime("%Y-%m-%d"),
        "labels": ["negative", "positive"],
        "intercept": float(fitted.clf.intercept_[0]),
        "threshold": threshold,
        "margin": 0.15,
        "config": result["chosen"],
        "metrics": {
            "test": {k: result["test"][k] for k in ("n", "accuracy", "macro_f1", "negative", "positive", "roc_auc")}
        },
        "data": {
            "source": URL,
            "name": "Vitamins and Supplements Customer Reviews (Turkish NLP Suite, D. Altinok)",
            "license": "CC BY-SA 4.0",
        },
        "features": features,
    }


def error_examples(rows: list[Example], y: np.ndarray, p: np.ndarray, threshold: float, k: int = 12) -> dict:
    """The most confident mistakes: the quickest way to see what the model does not understand."""
    fp = [i for i in np.argsort(-p) if y[i] == 0 and p[i] >= threshold][:k]
    fn = [i for i in np.argsort(p) if y[i] == 1 and p[i] < threshold][:k]
    pick = lambda idx: [{"text": rows[i].text[:300], "p_positive": round(float(p[i]), 3)} for i in idx]  # noqa: E731
    return {"negative_predicted_positive": pick(fp), "positive_predicted_negative": pick(fn)}
