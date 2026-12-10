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
