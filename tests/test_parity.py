"""The browser demo must score exactly like the Python runtime."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from trsent.model import DEFAULT_MODEL, Model
from trsent.text import tokenize

ROOT = Path(__file__).resolve().parents[1]
TEXTS = [
    "Ürün güzel ama kargo çok geç geldi",
    "İYİ DEĞİL!!! ISPARTA'dan geldi, 250 ml, www.ornek.com",
    "çoooook güzeeel 👍👍🙏🏻 teşekkürler",
    "kargo kargo kargo berbat berbat",
    "Fiyatına göre idare eder?",
    "",
    "   \n\t ",
    "ﬁyat çok yüksek – ½ fiyatına alınır",
    "Tavsiye ederim. Ama kutusu ezik geldi :( biraz üzüldüm",
]

NODE = """
import { readFileSync } from "node:fs";
const { Model, tokenize } = await import(process.argv[1]);
const model = new Model(JSON.parse(readFileSync(process.argv[2], "utf8")));
const texts = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(texts.map((t) => {
  const { z, tokens, scores } = model.logit(t);
  return { z, tokens, scores, tok: tokenize(t) };
})));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_port_matches_python():
    out = subprocess.run(
        ["node", "--input-type=module", "-e", NODE, (ROOT / "web" / "trsent.js").as_uri(), str(DEFAULT_MODEL)],
        input=json.dumps(TEXTS),
        capture_output=True,
        text=True,
        check=True,
    )
    model = Model.load()
    for text, js in zip(TEXTS, json.loads(out.stdout), strict=True):
        z, tokens, scores = model.logit(text)
        assert js["tok"] == tokenize(text), text
        assert js["tokens"] == tokens, text
        assert js["z"] == pytest.approx(z, abs=1e-9), text
        assert js["scores"] == pytest.approx(scores, abs=1e-9), text
