"""Turn per-letter scores into answers and summarize accuracy.

A "scorer" is any callable that takes a prompt string and returns a score for each of
A, B, C, D (higher = more likely). The model's answer is the highest-scoring letter.
Keeping this free of torch makes it easy to test and to plug in other back ends.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

from .data import LETTERS, Item, format_prompt

Scorer = Callable[[str], dict[str, float]]


def pick(scores: dict[str, float]) -> str:
    # Ties go to the earliest letter so results are deterministic.
    return max(LETTERS, key=lambda letter: (scores.get(letter, float("-inf")), -LETTERS.index(letter)))


def evaluate(items: Iterable[Item], scorer: Scorer, progress: Callable[[int], None] | None = None) -> list[dict]:
    records = []
    for n, item in enumerate(items, 1):
        scores = scorer(format_prompt(item))
        pred = pick(scores)
        records.append(
            {
                "id": item.id,
                "category": item.category,
                "pred": pred,
                "answer": item.answer_letter,
                "correct": pred == item.answer_letter,
                "scores": {k: round(float(v), 4) for k, v in scores.items()},
            }
        )
        if progress:
            progress(n)
    return records


def summarize(records: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r["correct"])
    total = len(records)
    right = sum(r["correct"] for r in records)
    return {
        "n": total,
        "accuracy": right / total if total else 0.0,
        "by_category": {c: sum(v) / len(v) for c, v in sorted(by_cat.items())},
    }
