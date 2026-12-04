"""Train on a tiny synthetic set: checks the pipeline end to end and that the JSON export scores like scikit-learn."""

import json
import random

import numpy as np
import pytest

pytest.importorskip("sklearn")

from trsent.data import Example
from trsent.model import Model
from trsent.train import train

POS = ["harika", "çok güzel", "tavsiye ederim", "memnun kaldım", "hızlı kargo", "orijinal ürün", "teşekkürler"]
NEG = ["berbat", "hiç beğenmedim", "iade ettim", "asla almayın", "bozuk geldi", "sahte ürün", "param çöpe gitti"]
FILL = ["ürün", "kutu", "kargo", "tadı", "fiyatı", "bu", "bir", "ve"]


def synthetic(n=900, seed=1):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        label = int(rnd.random() < 0.8)
        words = rnd.sample(POS if label else NEG, 2) + rnd.sample(FILL, 3) + [str(i)]  # unique texts
        rnd.shuffle(words)
        split = ("train", "val", "test")[i % 10 // 7 if i % 10 < 8 else 2]
        rows.append(Example(" ".join(words), label, i, split))
    return rows


def test_train_exports_a_model_that_matches_sklearn(tmp_path):
    rows = synthetic()
    out, report = tmp_path / "model.json", tmp_path / "metrics.json"
    result = train(rows, out, report, ks=(500,), cs=(1.0,), log=lambda *_: None)

    assert result["test"]["macro_f1"] > 0.95
    assert result["runs"][0]["model"] == "majority class"
    assert result["export_max_abs_diff"] < 1e-4  # JSON runtime vs scikit-learn on the test split
    assert {"negative_predicted_positive", "positive_predicted_negative"} <= json.loads(report.read_text())[
        "errors"
    ].keys()

    model = Model.load(out)
    spec = json.loads(out.read_text())
    assert spec["data"]["license"] == "CC BY-SA 4.0"
    assert 0.05 <= model.threshold <= 0.95
    probs = np.array([model.predict(e.text).positive_probability for e in rows if e.split == "test"])
    labels = np.array([e.label for e in rows if e.split == "test"])
    assert ((probs >= model.threshold) == labels).mean() > 0.95
