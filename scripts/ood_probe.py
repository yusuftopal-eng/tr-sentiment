"""
Out-of-domain probe: 36 short sentences written for this repository (restaurants, films, apps,
hotels, services, and deliberately tricky ones), scored by the bundled model.

Not a benchmark — far too small — but it shows where a model trained on supplement reviews
transfers and where it does not. Usage: uv run python scripts/ood_probe.py
"""

import csv
from collections import defaultdict
from pathlib import Path

from trsent.model import Model

model = Model.load()
rows = list(
    csv.DictReader((Path(__file__).parents[1] / "examples" / "ood_probe.tsv").open(encoding="utf-8"), delimiter="\t")
)
by_domain: dict[str, list[bool]] = defaultdict(list)
for row in rows:
    pred = model.predict(row["text"])
    ok = (pred.label == "positive") == (row["label"] == "1")
    by_domain[row["domain"]].append(ok)
    if not ok:
        print(f"  miss [{row['domain']}] p={pred.positive_probability:.2f}  {row['text']}")
print()
for domain, oks in by_domain.items():
    print(f"{domain:11} {sum(oks)}/{len(oks)}")
total = [ok for oks in by_domain.values() for ok in oks]
print(f"{'all':11} {sum(total)}/{len(total)} ({sum(total) / len(total):.0%})")
