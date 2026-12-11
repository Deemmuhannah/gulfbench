"""GulfBench demo: leaderboard, per-question results, and a live comparison of
Qwen2.5-1.5B-Instruct before and after LoRA fine-tuning on Saudi dialect."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
from pathlib import Path

import gradio as gr
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gulfbench.data import LETTERS, build_item, format_prompt, read_jsonl, rotate  # noqa: E402
from gulfbench.report import CATEGORY_NAMES  # noqa: E402
from gulfbench.scoring import pick  # noqa: E402

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf")
FINETUNED_NAME = ADAPTER
REPO_URL = "https://github.com/Deemmuhannah/gulfbench"
DATASET_URL = "https://huggingface.co/datasets/DeemAlmuhanna/gulfbench"
CATEGORIES = list(CATEGORY_NAMES)

QUESTIONS = read_jsonl(HERE / "data" / "questions.jsonl")
ROWS = {r["id"]: r for r in QUESTIONS}
ITEMS = {r["id"]: build_item(r) for r in QUESTIONS}
RESULTS = sorted(
    (json.loads(p.read_text(encoding="utf-8")) for p in (HERE / "results").glob("*.json")),
    key=lambda r: r["summary"].get("circular_accuracy", r["summary"]["accuracy"]),
    reverse=True,
)


def short(model: str) -> str:
    name = model.split("/")[-1]
    return f"{name} (fine-tuned)" if model == FINETUNED_NAME else name


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}"


# ---------------------------------------------------------------- leaderboard


def leaderboard() -> pd.DataFrame:
    rows = []
    for rank, r in enumerate(RESULTS, 1):
        s = r["summary"]
        row = {
            "Rank": rank,
            "Model": short(r["model"]),
            "Circular": pct(s.get("circular_accuracy")),
            "Standard": pct(s["accuracy"]),
        }
        for c in CATEGORIES:
            row[CATEGORY_NAMES[c]] = pct(s["by_category"].get(c))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- explore


def question_label(row: dict) -> str:
    return f"{row['id']}  ·  {row['sentence']}"


LABELS = {question_label(r): r["id"] for r in QUESTIONS}


def rtl(text: str) -> str:
    return f'<div dir="rtl" style="text-align:right">{text}</div>'


def show_question(label: str):
    if not label:
        return "", pd.DataFrame()
    qid = LABELS[label]
    item, row = ITEMS[qid], ROWS[qid]
    lines = [
        f"**{CATEGORY_NAMES[row['category']]}** · `{qid}`",
        "",
        rtl(f"<b>{item.question.replace(chr(10), '<br>')}</b>"),
        "",
        "| Option | Meaning | |",
        "|---|---|---|",
    ]
    for i, choice in enumerate(item.choices):
        lines.append(f"| {LETTERS[i]} | {choice} | {'correct answer' if i == item.answer else ''} |")
    table = []
    for r in RESULTS:
        rec = next((x for x in r["records"] if x["id"] == qid), None)
        if not rec:
            continue
        circ = rec.get("circular_preds")
        right = sum(p == a for p, a in zip(circ, rec["circular_answers"])) if circ else None
        table.append(
            {
                "Model": short(r["model"]),
                "Picked": f"{rec['pred']}. {item.choices[LETTERS.index(rec['pred'])]}",
                "Standard": "correct" if rec["correct"] else "wrong",
                "Circular": "-" if right is None else f"{right}/4" + (" (pass)" if right == 4 else ""),
            }
        )
    return "\n".join(lines), pd.DataFrame(table)


# ---------------------------------------------------------------- live models

_lock = threading.Lock()
_state: dict = {}


def load_models():
    with _lock:
        if "model" in _state:
            return _state
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from gulfbench.models import HFScorer

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, ADAPTER)
        model.eval()
        _state.update(
            torch=torch,
            model=model,
            tokenizer=tokenizer,
            scorer=HFScorer.from_loaded(model, tokenizer, ADAPTER),
        )
        return _state


def run_both(fn):
    """Run fn() with the adapter switched off (base model) and on (fine-tuned)."""
    st = load_models()
    with st["model"].disable_adapter():
        base = fn(st)
    tuned = fn(st)
    return base, tuned


def score_item(item):
    def fn(st):
        scorer = st["scorer"]
        logp = scorer(format_prompt(item))
        z = [math.exp(logp[letter]) for letter in LETTERS]
        probs = [v / sum(z) for v in z]
        circular = sum(pick(scorer(format_prompt(rotate(item, k)))) == rotate(item, k).answer_letter for k in range(4))
        return probs, circular

    return run_both(fn)


def compare(sentence, target, correct, w1, w2, w3):
    fields = [sentence, correct, w1, w2, w3]
    if not all(f and f.strip() for f in fields):
        raise gr.Error("Fill in the sentence, the correct meaning and three wrong meanings.")
    if len({correct.strip(), w1.strip(), w2.strip(), w3.strip()}) < 4:
        raise gr.Error("The four meanings must all be different.")
    row = {
        "id": "live-" + hashlib.sha256(sentence.encode()).hexdigest()[:8],
        "category": "vocab",
        "sentence": sentence.strip(),
        "target": (target or "").strip() or None,
        "correct": correct.strip(),
        "distractors": [w1.strip(), w2.strip(), w3.strip()],
    }
    item = build_item(row)
    (bp, bc), (tp, tc) = score_item(item)
    table = pd.DataFrame(
        {
            "Option": [f"{LETTERS[i]}. {c}" + ("  (correct)" if i == item.answer else "") for i, c in enumerate(item.choices)],
            "Base model": [f"{p * 100:.1f}%" for p in bp],
            "Fine-tuned": [f"{p * 100:.1f}%" for p in tp],
        }
    )

    def verdict(name, probs, circ):
        guess = max(range(4), key=lambda i: probs[i])
        ok = "correct" if guess == item.answer else "wrong"
        return f"**{name}:** picked {LETTERS[guess]} ({ok}), circular {circ}/4" + (" (pass)" if circ == 4 else "")

    summary = verdict("Base model", bp, bc) + "  \n" + verdict("Fine-tuned", tp, tc)
    return summary, table


def fill_from_benchmark(label):
    if not label:
        return [gr.update()] * 6
    row = ROWS[LABELS[label]]
    return row["sentence"], row.get("target") or "", row["correct"], *row["distractors"]


def explain(phrase):
    if not phrase or not phrase.strip():
        raise gr.Error("Type a word or phrase.")
    prompt = f"ما معنى «{phrase.strip()}» في اللهجة السعودية؟ أجب بجملة أو جملتين باللغة العربية الفصحى."

    def fn(st):
        tok, model, torch = st["tokenizer"], st["model"], st["torch"]
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False, repetition_penalty=1.1)
        return tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    base, tuned = run_both(fn)
    return rtl(base), rtl(tuned)


# ---------------------------------------------------------------- UI

ABOUT = f"""
# GulfBench

How well do open-weight language models understand **Gulf and Saudi Arabic dialect**?
GulfBench has 150 multiple-choice questions on dialect vocabulary, social phrases, grammar and proverbs,
each reviewed by a native Saudi speaker.

**Circular** asks every question four times with the options rotated, and counts it only if all four answers
are right. It removes the advantage a model gets from favouring one letter.
**Standard** is a single pass. Random guessing scores about 25% standard and 0.4% circular.

[Code]({REPO_URL}) · [Dataset]({DATASET_URL}) · [Fine-tuned adapter](https://huggingface.co/{ADAPTER})
"""

with gr.Blocks(title="GulfBench") as demo:
    gr.Markdown(ABOUT)
    with gr.Tab("Leaderboard"):
        gr.Dataframe(leaderboard(), interactive=False, wrap=True)
        if (HERE / "results" / "leaderboard.png").exists():
            gr.Image(str(HERE / "results" / "leaderboard.png"), show_label=False, interactive=False)

    with gr.Tab("Explore questions"):
        q = gr.Dropdown(list(LABELS), label="Question", value=list(LABELS)[0])
        q_text = gr.Markdown()
        q_table = gr.Dataframe(interactive=False, wrap=True)
        q.change(show_question, q, [q_text, q_table])
        demo.load(show_question, q, [q_text, q_table])

    with gr.Tab("Before vs. after fine-tuning"):
        gr.Markdown(
            f"Compare `{BASE_MODEL}` with the same model after LoRA fine-tuning on Saudi-dialect conversations. "
            "Runs on CPU, so each comparison takes a few seconds (the first one also loads the model)."
        )
        with gr.Row():
            with gr.Column():
                start = gr.Dropdown(list(LABELS), label="Start from a benchmark question (optional)", value=None)
                sentence = gr.Textbox(label="Dialect sentence", rtl=True, placeholder="الولد يعيّي ياكل")
                target = gr.Textbox(label="Word or phrase to explain (optional)", rtl=True, placeholder="يعيّي")
                correct = gr.Textbox(label="Correct meaning", rtl=True, placeholder="يرفض")
                w1 = gr.Textbox(label="Wrong meaning 1", rtl=True, placeholder="يتعب")
                w2 = gr.Textbox(label="Wrong meaning 2", rtl=True, placeholder="يحب")
                w3 = gr.Textbox(label="Wrong meaning 3", rtl=True, placeholder="يبدأ")
                go = gr.Button("Compare", variant="primary")
            with gr.Column():
                verdict_md = gr.Markdown()
                probs = gr.Dataframe(interactive=False, wrap=True, label="Probability of each option")
        start.change(fill_from_benchmark, start, [sentence, target, correct, w1, w2, w3])
        go.click(compare, [sentence, target, correct, w1, w2, w3], [verdict_md, probs])

        gr.Markdown("### Ask both models what a phrase means")
        phrase = gr.Textbox(label="Word or phrase", rtl=True, placeholder="طق حنك")
        ask = gr.Button("Explain")
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Base model**")
                base_out = gr.Markdown()
            with gr.Column():
                gr.Markdown("**Fine-tuned**")
                tuned_out = gr.Markdown()
        ask.click(explain, phrase, [base_out, tuned_out])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
