"""
Dataset: "Vitamins and Supplements Customer Reviews" (Duygu Altinok, Turkish NLP Suite), CC BY-SA 4.0.
~240k Turkish reviews with 1-5 star ratings. Not stored in this repository; `trsent download` fetches it.

Labels: 1-2 stars -> negative, 4-5 stars -> positive, 3 stars dropped (mixed, and the stars of a
3-star review say little about its text).
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .text import normalize

URL = "https://raw.githubusercontent.com/turkish-nlp-suite/Vitamins-Supplements-Reviews/main/urunler-yorumlar.json"
SHA256 = "5599cd943f8d4f1e2b9f3905dff5b9344d619c600fe5642dd0d86ac8da0d244d"
DEFAULT_PATH = Path("data/urunler-yorumlar.json")


@dataclass(frozen=True)
class Example:
    text: str
    label: int  # 1 positive, 0 negative
    product_id: int
    split: str


def download(path: Path = DEFAULT_PATH) -> Path:
    if path.exists() and _sha256(path) == SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    if (digest := _sha256(tmp)) != SHA256:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {URL}: {digest}")
    tmp.replace(path)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def star_to_label(star: int) -> int | None:
    if star <= 2:
        return 0
    if star >= 4:
        return 1
    return None


def split_of(product_id: int) -> str:
    """
    Split by product, not by review: reviews of one product share vocabulary (its name, taste, smell),
    so a random split would leak it into the test set and overstate accuracy.
    Deterministic, by product: 70% train, 10% validation, 20% test (the test set needs enough negatives).
    """
    bucket = zlib.crc32(str(product_id).encode()) % 10
    return "test" if bucket in (0, 1) else "val" if bucket == 2 else "train"


def examples(products: Iterable[dict]) -> list[Example]:
    """
    Labelled, de-duplicated examples. Short reviews repeat a lot ("harika", "teşekkürler"); keeping
    duplicates would weight them many times and, across splits, test on training data. Texts that
    appear with both labels are dropped as ambiguous.
    """
    seen: dict[str, Example | None] = {}
    for product in products:
        pid = int(product["id"])
        for review in product["reviews"]:
            label = star_to_label(int(review["star"]))
            text = review["review"].strip()
            if label is None or not text:
                continue
            key = normalize(text).strip()
            if not key:
                continue
            if key in seen:
                prev = seen[key]
                if prev is not None and prev.label != label:
                    seen[key] = None
                continue
            seen[key] = Example(text, label, pid, split_of(pid))
    return [e for e in seen.values() if e is not None]


def load(path: Path = DEFAULT_PATH) -> list[Example]:
    return examples(json.loads(path.read_text(encoding="utf-8")))
