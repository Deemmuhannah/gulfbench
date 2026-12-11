"""Command line: `gulfbench validate | run | report`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .data import DEFAULT_PATH, load_items, read_jsonl, validate
from .scoring import evaluate, summarize


def cmd_validate(args) -> int:
    rows = read_jsonl(args.data)
    problems = validate(rows)
    for p in problems:
        print(p)
    drafts = sum(r.get("status") == "draft" for r in rows)
    print(f"{len(rows)} questions, {len(problems)} problems, {drafts} still marked draft")
    return 1 if problems else 0


def cmd_run(args) -> int:
    items = load_items(args.data)
    if args.limit:
        items = items[: args.limit]

    if args.model == "random":
        from .models import RandomScorer

        scorer = RandomScorer()
    else:
        from .models import HFScorer

        print(f"Loading {args.model} ...", flush=True)
        scorer = HFScorer(args.model, load_in_4bit=args.four_bit, device=args.device)
        if args.name:
            scorer.name = args.name

    start = time.time()
    total = len(items) * (4 if args.circular else 1)

    def progress(n: int) -> None:
        if n % 20 == 0 or n == total:
            print(f"  {n}/{total} prompts  ({time.time() - start:.0f}s)", flush=True)

    records = evaluate(items, scorer, progress, circular=args.circular)
    summary = summarize(records)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (scorer.name.replace("/", "__") + ".json")
    out.write_text(
        json.dumps({"model": scorer.name, "summary": summary, "records": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"{scorer.name}: {summary['accuracy']:.1%} on {summary['n']} questions -> {out}")
    for cat, acc in summary["by_category"].items():
        print(f"  {cat:8s} {acc:.1%}")
    if "circular_accuracy" in summary:
        print(f"  circular {summary['circular_accuracy']:.1%}")
    return 0


def cmd_report(args) -> int:
    from .report import write_report

    md = write_report(args.results, args.out)
    print(md.read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gulfbench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="check the question file")
    p.add_argument("--data", default=DEFAULT_PATH)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="score one model")
    p.add_argument("--model", required=True, help="Hugging Face model id, or 'random'")
    p.add_argument("--data", default=DEFAULT_PATH)
    p.add_argument("--out", default="results")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions")
    p.add_argument("--4bit", dest="four_bit", action="store_true", help="load in 4-bit (needs a GPU + bitsandbytes)")
    p.add_argument("--device", choices=["cpu", "auto"], default="auto")
    p.add_argument("--name", help="name to report results under (default: the model id or path)")
    p.add_argument(
        "--circular",
        action="store_true",
        help="also ask each question with the choices rotated 4 ways; correct only if all 4 are right",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="build the leaderboard from results/")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
