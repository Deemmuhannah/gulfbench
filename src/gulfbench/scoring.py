"""Turn per-letter scores into answers and summarize accuracy.

A "scorer" is any callable that takes a prompt string and returns a score for each of
A, B, C, D (higher = more likely). The model's answer is the highest-scoring letter.
Keeping this free of torch makes it easy to test and to plug in other back ends.

Circular evaluation (as in MMBench) asks every question four times, rotating the choices so
the correct answer sits under each letter once. A question only counts as correct if the
model gets all four right. This removes the advantage a model gets from favouring one
letter, so the score reflects understanding rather than position bias.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

from .data import LETTERS, Item, format_prompt, rotate

Scorer = Callable[[str], dict[str, float]]


def pick(scores: dict[str, float]) -> str:
    # Ties go to the earliest letter so results are deterministic.
    return max(LETTERS, key=lambda letter: (scores.get(letter, float("-inf")), -LETTERS.index(letter)))


def evaluate(
    items: Iterable[Item],
    scorer: Scorer,
    progress: Callable[[int], None] | None = None,
    circular: bool = False,
) -> list[dict]:
    items = list(items)
    records = []
    done = 0
    # Pass 1: the standard order. Done first and on its own so the standard result is the
    # same whether or not circular evaluation is switched on.
    for item in items:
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
        done += 1
        if progress:
            progress(done)
    if not circular:
        return records
    # Pass 2: the other three rotations.
    for item, record in zip(items, records):
        preds, answers = [record["pred"]], [record["answer"]]
        for k in range(1, len(item.choices)):
            rotated = rotate(item, k)
            preds.append(pick(scorer(format_prompt(rotated))))
            answers.append(rotated.answer_letter)
        record["circular_preds"] = preds
        record["circular_answers"] = answers
        record["circular_correct"] = preds == answers
        done += len(item.choices) - 1
        if progress:
            progress(done)
    return records


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(records: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r["correct"])
    summary = {
        "n": len(records),
        "accuracy": _rate([r["correct"] for r in records]),
        "by_category": {c: _rate(v) for c, v in sorted(by_cat.items())},
    }
    if records and all("circular_correct" in r for r in records):
        circ: dict[str, list[bool]] = defaultdict(list)
        for r in records:
            circ[r["category"]].append(r["circular_correct"])
        summary["circular_accuracy"] = _rate([r["circular_correct"] for r in records])
        summary["circular_by_category"] = {c: _rate(v) for c, v in sorted(circ.items())}
    return summary
