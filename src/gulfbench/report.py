"""Collect results/*.json into a leaderboard table and a chart."""

from __future__ import annotations

import json
from pathlib import Path

from .data import CATEGORIES

CATEGORY_NAMES = {"vocab": "Vocabulary", "phrase": "Social phrases", "grammar": "Grammar", "idiom": "Proverbs"}


def load_results(results_dir: Path | str) -> list[dict]:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    # Rank by the circular score when every result has one: it is the stricter measure.
    key = "circular_accuracy" if results and all("circular_accuracy" in r["summary"] for r in results) else "accuracy"
    return sorted(results, key=lambda r: (r["summary"][key], r["summary"]["accuracy"]), reverse=True)


def has_circular(results: list[dict]) -> bool:
    return bool(results) and all("circular_accuracy" in r["summary"] for r in results)


def leaderboard_markdown(results: list[dict]) -> str:
    circular = has_circular(results)
    head = ["Rank", "Model"] + (["Circular"] if circular else []) + ["Standard"] + [CATEGORY_NAMES[c] for c in CATEGORIES]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rank, r in enumerate(results, 1):
        s = r["summary"]
        cells = [str(rank), f"`{r['model']}`"]
        if circular:
            cells.append(f"**{s['circular_accuracy']:.1%}**")
        cells.append(f"{s['accuracy']:.1%}" if circular else f"**{s['accuracy']:.1%}**")
        cells += [f"{s['by_category'][c]:.1%}" if c in s["by_category"] else "-" for c in CATEGORIES]
        lines.append("| " + " | ".join(cells) + " |")
    n = results[0]["summary"]["n"] if results else 0
    lines.append("")
    lines.append(f"{n} questions, 4 choices each. Random guessing scores about 25%.")
    if circular:
        lines.append(
            "Circular: each question is asked 4 times with the choices rotated, and counts only if all 4 "
            "answers are right. Random guessing scores about 0.4%. Category columns use the standard score."
        )
    return "\n".join(lines)


def plot(results: list[dict], out: Path | str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    circular = has_circular(results)
    names = [r["model"].split("/")[-1] for r in results][::-1]
    standard = [r["summary"]["accuracy"] * 100 for r in results][::-1]
    fig, ax = plt.subplots(figsize=(8, (0.75 if circular else 0.5) * len(names) + 1.5))
    if circular:
        circ = [r["summary"]["circular_accuracy"] * 100 for r in results][::-1]
        ys = list(range(len(names)))
        h = 0.38
        b1 = ax.barh([y + h / 2 for y in ys], standard, height=h, color="#2a7f62", label="Standard")
        b2 = ax.barh([y - h / 2 for y in ys], circ, height=h, color="#9cc9b6", label="Circular (all 4 rotations right)")
        ax.set_yticks(ys, names)
        ax.bar_label(b1, fmt="%.0f%%", padding=3, fontsize=8)
        ax.bar_label(b2, fmt="%.0f%%", padding=3, fontsize=8)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    else:
        bars = ax.barh(names, standard, color="#2a7f62")
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.axvline(25, color="#999999", linestyle="--", linewidth=1)
    ax.text(25.8, len(names) - 0.55, "random guess (standard)", color="#777777", fontsize=8)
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
