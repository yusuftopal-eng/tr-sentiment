"""Command line: trsent predict | download | train | serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .model import DEFAULT_MODEL, Model


def cmd_predict(args: argparse.Namespace) -> int:
    model = Model.load(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for text in texts:
        pred = model.predict(text)
        if args.json:
            print(
                json.dumps(
                    {
                        "text": text,
                        "label": pred.label,
                        "positive_probability": round(pred.positive_probability, 4),
                        "confident": pred.confident,
                        "top_tokens": pred.top_tokens(),
                    },
                    ensure_ascii=False,
                )
            )
            continue
        mark = "+" if pred.label == "positive" else "-"
        unsure = "" if pred.confident else "  (unsure)"
        print(f"{mark} {pred.label:8} p={pred.positive_probability:.3f}{unsure}  {text}")
        if args.explain:
            for tok, score in pred.top_tokens():
                print(f"      {score:+.3f}  {tok}")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from .data import download

    print(download(args.path))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .data import download, load
    from .train import train

    result = train(load(download(args.data)), args.out, args.report)
    print(json.dumps(result["test"], indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("trsent.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trsent", description="Turkish sentiment analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify texts given as arguments or one per line on stdin")
    p.add_argument("text", nargs="*")
    p.add_argument("--explain", action="store_true", help="show the words that drove each decision")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("download", help="download the training data (CC BY-SA 4.0)")
    p.add_argument("--path", type=Path, default=Path("data/urunler-yorumlar.json"))
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("train", help="train, evaluate and export a model (needs the 'train' extra)")
    p.add_argument("--data", type=Path, default=Path("data/urunler-yorumlar.json"))
    p.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--report", type=Path, default=Path("reports/metrics.json"))
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("serve", help="run the HTTP API (needs the 'api' extra)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:  # missing file, bad model, download error
        print(f"trsent: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
