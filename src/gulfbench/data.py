"""Load the question file, check it, and turn each question into a multiple-choice prompt.

Source questions store the right answer separately from the wrong ones. When an item is
built, the four choices are shuffled with a seed taken from the item id, so the correct
letter is spread evenly over A-D and is the same on every run.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

LETTERS = "ABCD"
CATEGORIES = ("vocab", "phrase", "grammar", "idiom")
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "questions.jsonl"

INSTRUCTION = (
    "السؤال التالي عن اللهجة الخليجية. اختر المعنى الصحيح.\n"
    "أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D)."
)


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    sentence: str
    question: str
    choices: tuple[str, ...]
    answer: int  # index into choices

    @property
    def answer_letter(self) -> str:
        return LETTERS[self.answer]


def read_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
    return rows


def validate(rows: list[dict]) -> list[str]:
    """Return a list of problems; empty means the file is good."""
    problems = []
    seen = set()
    for row in rows:
        rid = row.get("id", "<no id>")
        for key in ("id", "category", "sentence", "correct", "distractors"):
            if not row.get(key):
                problems.append(f"{rid}: missing '{key}'")
        if rid in seen:
            problems.append(f"{rid}: duplicate id")
        seen.add(rid)
        if row.get("category") and row["category"] not in CATEGORIES:
            problems.append(f"{rid}: unknown category '{row['category']}'")
        distractors = row.get("distractors") or []
        if len(distractors) != 3:
            problems.append(f"{rid}: needs exactly 3 distractors, has {len(distractors)}")
        options = [row.get("correct")] + list(distractors)
        if len(set(options)) != len(options):
            problems.append(f"{rid}: choices are not all different")
    return problems


def make_question(row: dict) -> str:
    target = row.get("target")
    if target:
        return f"في الجملة: «{row['sentence']}»\nما معنى «{target}»؟"
    return f"ما معنى العبارة: «{row['sentence']}»؟"


def build_item(row: dict) -> Item:
    options = [row["correct"], *row["distractors"]]
    seed = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16)
    order = list(range(len(options)))
    random.Random(seed).shuffle(order)
    choices = tuple(options[i] for i in order)
    return Item(
        id=row["id"],
        category=row["category"],
        sentence=row["sentence"],
        question=make_question(row),
        choices=choices,
        answer=order.index(0),
    )


def load_items(path: Path | str = DEFAULT_PATH) -> list[Item]:
    rows = read_jsonl(path)
    problems = validate(rows)
    if problems:
        raise ValueError("Question file has problems:\n" + "\n".join(problems))
    return [build_item(r) for r in rows]


def rotate(item: Item, k: int) -> Item:
    """Shift the choices k places to the left. Used by circular evaluation: across the four
    rotations the correct answer appears once under each letter."""
    n = len(item.choices)
    k %= n
    return Item(
        id=item.id,
        category=item.category,
        sentence=item.sentence,
        question=item.question,
        choices=item.choices[k:] + item.choices[:k],
        answer=(item.answer - k) % n,
    )


def format_prompt(item: Item) -> str:
    lines = [INSTRUCTION, "", item.question, ""]
    lines += [f"{LETTERS[i]}. {c}" for i, c in enumerate(item.choices)]
    lines += ["", "الإجابة:"]
    return "\n".join(lines)
