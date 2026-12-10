"""Collect results/*.json into a leaderboard table and a chart."""

from __future__ import annotations

import json
from pathlib import Path

from .data import CATEGORIES

CATEGORY_NAMES = {"vocab": "Vocabulary", "phrase": "Social phrases", "grammar": "Grammar", "idiom": "Proverbs"}


def load_results(results_dir: Path | str) -> list[dict]:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    return sorted(results, key=lambda r: r["summary"]["accuracy"], reverse=True)


def leaderboard_markdown(results: list[dict]) -> str:
    head = ["Rank", "Model", "Overall"] + [CATEGORY_NAMES[c] for c in CATEGORIES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rank, r in enumerate(results, 1):
        s = r["summary"]
        cells = [str(rank), f"`{r['model']}`", f"**{s['accuracy']:.1%}**"]
        cells += [f"{s['by_category'][c]:.1%}" if c in s["by_category"] else "-" for c in CATEGORIES]
        lines.append("| " + " | ".join(cells) + " |")
    n = results[0]["summary"]["n"] if results else 0
    lines.append("")
    lines.append(f"{n} questions, 4 choices each. Random guessing scores about 25%.")
    return "\n".join(lines)


def plot(results: list[dict], out: Path | str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"].split("/")[-1] for r in results][::-1]
    scores = [r["summary"]["accuracy"] * 100 for r in results][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.5))
    bars = ax.barh(names, scores, color="#2a7f62")
    ax.axvline(25, color="#999999", linestyle="--", linewidth=1)
    ax.text(25.8, len(names) - 0.55, "random guess", color="#777777", fontsize=8)
    ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("GulfBench: Gulf Arabic dialect understanding")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_report(results_dir: Path | str, out_dir: Path | str) -> Path:
    results = load_results(results_dir)
    if not results:
        raise SystemExit(f"No result files in {results_dir}. Run `gulfbench run` first.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "leaderboard.md"
    md.write_text("# GulfBench leaderboard\n\n![chart](leaderboard.png)\n\n" + leaderboard_markdown(results) + "\n", encoding="utf-8")
    try:
        plot(results, out_dir / "leaderboard.png")
    except ImportError:
        print("matplotlib not installed; skipped the chart (pip install -e .[report]).")
    return md
