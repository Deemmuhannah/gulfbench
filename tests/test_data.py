from collections import Counter

from gulfbench.data import LETTERS, build_item, format_prompt, load_items, read_jsonl, validate, DEFAULT_PATH

ROW = {"id": "x1", "category": "vocab", "sentence": "وش تبي؟", "target": "وش", "correct": "ماذا", "distractors": ["متى", "أين", "لماذا"]}


def test_real_question_file_is_valid():
    assert validate(read_jsonl(DEFAULT_PATH)) == []
    assert len(load_items()) >= 50


def test_correct_answer_survives_shuffle():
    item = build_item(ROW)
    assert item.choices[item.answer] == "ماذا"
    assert sorted(item.choices) == sorted(["ماذا", "متى", "أين", "لماذا"])


def test_shuffle_is_deterministic():
    assert build_item(ROW) == build_item(ROW)


def test_answers_are_spread_over_letters():
    counts = Counter(item.answer_letter for item in load_items())
    assert set(counts) == set(LETTERS)
    # No letter should hold more than 40% of answers, or a model could win by always guessing it.
    assert max(counts.values()) / sum(counts.values()) < 0.4


def test_validate_catches_problems():
    bad = [dict(ROW, distractors=["متى", "متى"]), dict(ROW), dict(ROW, id="x2", category="nope")]
    problems = "\n".join(validate(bad))
    assert "exactly 3 distractors" in problems
    assert "duplicate id" in problems
    assert "unknown category" in problems


def test_prompt_lists_all_choices():
    item = build_item(ROW)
    prompt = format_prompt(item)
    for letter, choice in zip(LETTERS, item.choices):
        assert f"{letter}. {choice}" in prompt
    assert "«وش»" in prompt


def test_question_without_target_asks_about_whole_phrase():
    row = {k: v for k, v in ROW.items() if k != "target"}
    assert "ما معنى العبارة" in build_item(row).question
