import json

from gulfbench.cli import main
from gulfbench.data import load_items
from gulfbench.report import leaderboard_markdown, load_results
from gulfbench.scoring import evaluate, pick, summarize


def test_pick_highest_and_breaks_ties_to_first():
    assert pick({"A": -3, "B": -1, "C": -2, "D": -5}) == "B"
    assert pick({"A": 0, "B": 0, "C": 0, "D": 0}) == "A"


def test_oracle_scores_100_percent():
    items = load_items()
    answers = {}

    # The scorer only sees the prompt, so map prompts back to answers first.
    from gulfbench.data import format_prompt

    for it in items:
        answers[format_prompt(it)] = it.answer_letter

    def oracle(prompt):
        return {l: (1.0 if l == answers[prompt] else 0.0) for l in "ABCD"}

    summary = summarize(evaluate(items, oracle))
    assert summary["accuracy"] == 1.0
    assert set(summary["by_category"]) == {"vocab", "phrase", "grammar", "idiom"}


def test_always_a_is_near_chance():
    items = load_items()
    summary = summarize(evaluate(items, lambda p: {"A": 1, "B": 0, "C": 0, "D": 0}))
    assert 0.1 < summary["accuracy"] < 0.4


def test_cli_run_and_report_with_random_baseline(tmp_path, capsys):
    assert main(["run", "--model", "random", "--out", str(tmp_path)]) == 0
    saved = json.loads((tmp_path / "random-baseline.json").read_text(encoding="utf-8"))
    assert saved["summary"]["n"] == len(load_items())

    results = load_results(tmp_path)
    table = leaderboard_markdown(results)
    assert "random-baseline" in table and "| 1 |" in table


def _oracle_for(items):
    from gulfbench.data import format_prompt, rotate

    answers = {}
    for it in items:
        for k in range(4):
            r = rotate(it, k)
            answers[format_prompt(r)] = r.answer_letter
    return lambda prompt: {l: (1.0 if l == answers[prompt] else 0.0) for l in "ABCD"}


def test_rotation_moves_answer_to_every_letter():
    from gulfbench.data import rotate

    for it in load_items():
        letters = {rotate(it, k).answer_letter for k in range(4)}
        assert letters == set("ABCD")
        assert rotate(it, 0) == it
        for k in range(4):
            r = rotate(it, k)
            assert r.choices[r.answer] == it.choices[it.answer]


def test_circular_oracle_is_perfect_and_letter_bias_scores_zero():
    items = load_items()
    s = summarize(evaluate(items, _oracle_for(items), circular=True))
    assert s["accuracy"] == 1.0 and s["circular_accuracy"] == 1.0
    always_a = summarize(evaluate(items, lambda p: {"A": 1, "B": 0, "C": 0, "D": 0}, circular=True))
    assert always_a["accuracy"] > 0.1
    assert always_a["circular_accuracy"] == 0.0


def test_circular_does_not_change_standard_result():
    items = load_items()
    from gulfbench.models import RandomScorer

    plain = summarize(evaluate(items, RandomScorer()))
    circ = summarize(evaluate(items, RandomScorer(), circular=True))
    assert plain["accuracy"] == circ["accuracy"]
    assert "circular_accuracy" not in plain


def test_cli_circular_report(tmp_path):
    assert main(["run", "--model", "random", "--circular", "--out", str(tmp_path)]) == 0
    saved = json.loads((tmp_path / "random-baseline.json").read_text(encoding="utf-8"))
    assert 0.0 <= saved["summary"]["circular_accuracy"] < 0.1
    table = leaderboard_markdown(load_results(tmp_path))
    assert "Circular" in table
