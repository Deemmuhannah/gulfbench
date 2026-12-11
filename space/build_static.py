"""Build the static GulfBench Space (a single index.html with the results embedded).

Usage:
  python space/build_static.py --out build/space_static
  hf upload DeemAlmuhanna/gulfbench build/space_static . --repo-type space
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gulfbench.data import DEFAULT_PATH, LETTERS, build_item, read_jsonl  # noqa: E402
from gulfbench.report import CATEGORY_NAMES, load_results  # noqa: E402

FINETUNED = "DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf"
BASE = "Qwen/Qwen2.5-1.5B-Instruct"

README = """---
title: GulfBench
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: How well do open LLMs understand Gulf and Saudi Arabic?
datasets:
- DeemAlmuhanna/gulfbench
models:
- DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf
---

# GulfBench explorer

Leaderboard, per-question results and a fine-tuning comparison for
[GulfBench](https://github.com/Deemmuhannah/gulfbench), a benchmark of Gulf and Saudi Arabic dialect understanding.
"""


def collect() -> dict:
    rows = read_jsonl(DEFAULT_PATH)
    results = load_results(ROOT / "results")
    models = []
    for r in results:
        s = r["summary"]
        by_id = {}
        for rec in r["records"]:
            circ = rec.get("circular_preds")
            by_id[rec["id"]] = {
                "p": LETTERS.index(rec["pred"]),
                "ok": rec["correct"],
                "c": sum(a == b for a, b in zip(circ, rec["circular_answers"])) if circ else None,
            }
        models.append(
            {
                "id": r["model"],
                "name": r["model"].split("/")[-1],
                "finetuned": r["model"] == FINETUNED,
                "standard": s["accuracy"],
                "circular": s.get("circular_accuracy"),
                "cats": s["by_category"],
                "answers": by_id,
            }
        )
    questions = []
    for row in rows:
        item = build_item(row)
        questions.append(
            {
                "id": item.id,
                "cat": item.category,
                "sentence": row["sentence"],
                "question": item.question,
                "choices": list(item.choices),
                "answer": item.answer,
            }
        )
    return {"models": models, "questions": questions, "categories": CATEGORY_NAMES, "base": BASE, "finetuned": FINETUNED}


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GulfBench</title>
<style>
  :root { --fg:#1d2327; --muted:#5f6b73; --line:#e3e7ea; --bg:#ffffff; --soft:#f5f7f8; --accent:#2a7f62; --accent-soft:#9cc9b6; --bad:#b3412e; }
  * { box-sizing: border-box; }
  body { margin:0; font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans Arabic", sans-serif; color:var(--fg); background:var(--bg); }
  main { max-width: 1040px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 28px; margin: 0 0 6px; }
  h2 { font-size: 18px; margin: 28px 0 10px; }
  p { margin: 6px 0 12px; }
  .lead { color: var(--muted); max-width: 760px; }
  .links a { color: var(--accent); text-decoration: none; margin-right: 18px; font-weight: 500; }
  .links a:hover { text-decoration: underline; }
  nav { display:flex; gap:4px; border-bottom:1px solid var(--line); margin: 24px 0 18px; }
  nav button { font: inherit; background:none; border:none; padding:10px 14px; cursor:pointer; color:var(--muted); border-bottom:2px solid transparent; }
  nav button[aria-selected="true"] { color:var(--fg); border-bottom-color: var(--accent); font-weight:600; }
  section[hidden] { display:none; }
  table { border-collapse: collapse; width:100%; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align:left; vertical-align: top; }
  th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight:600; }
  td.num, th.num { text-align:right; }
  tr.ft td { background: #f0f7f4; }
  .tag { display:inline-block; font-size:11px; padding:1px 6px; border-radius:4px; background:var(--soft); color:var(--muted); margin-left:6px; }
  .bar { position:relative; height:8px; background:var(--soft); border-radius:4px; min-width:120px; }
  .bar span { position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:var(--accent); }
  .bar span.c { background: var(--accent-soft); }
  .note { color:var(--muted); font-size:13px; }
  .ar { direction: rtl; text-align: right; font-size: 17px; }
  .controls { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px; }
  select, input { font: inherit; padding: 7px 10px; border:1px solid var(--line); border-radius:6px; background:#fff; }
  .card { border:1px solid var(--line); border-radius:8px; padding:16px 18px; margin-bottom:14px; }
  .opts td.ar { font-size:15px; }
  .ok { color: var(--accent); font-weight:600; }
  .no { color: var(--bad); font-weight:600; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px,1fr)); gap:12px; margin: 12px 0 18px; }
  .stat { background:var(--soft); border-radius:8px; padding:12px 14px; }
  .stat b { display:block; font-size:22px; }
  img { max-width:100%; height:auto; }
  footer { margin-top:40px; color:var(--muted); font-size:13px; }
</style>
</head>
<body>
<main>
  <h1>GulfBench</h1>
  <p class="lead">How well do open-weight language models understand Gulf and Saudi Arabic dialect? 150 multiple-choice questions on dialect vocabulary, social phrases, grammar and proverbs, each reviewed by a native Saudi speaker.</p>
  <p class="links">
    <a href="https://github.com/Deemmuhannah/gulfbench">Code</a>
    <a href="https://huggingface.co/datasets/DeemAlmuhanna/gulfbench">Dataset</a>
    <a href="https://huggingface.co/DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf">Fine-tuned adapter</a>
  </p>

  <nav role="tablist">
    <button role="tab" aria-selected="true" data-tab="lb">Leaderboard</button>
    <button role="tab" aria-selected="false" data-tab="qs">Explore questions</button>
    <button role="tab" aria-selected="false" data-tab="ft">Fine-tuning experiment</button>
  </nav>

  <section id="lb">
    <p class="note"><b>Circular</b> asks each question four times with the options rotated and counts it only if all four answers are correct; it removes the advantage of favouring one letter. <b>Standard</b> is a single pass. Random guessing scores about 25% standard and 0.4% circular. Category columns use the standard score.</p>
    <table id="lbt"></table>
    <h2>Chart</h2>
    <img src="leaderboard.png" alt="GulfBench leaderboard chart: standard and circular accuracy per model">
  </section>

  <section id="qs" hidden>
    <div class="controls">
      <select id="cat"></select>
      <select id="filter">
        <option value="all">All questions</option>
        <option value="hard">Hardest (most models wrong)</option>
      </select>
      <select id="q" style="min-width:320px"></select>
    </div>
    <div id="qview"></div>
  </section>

  <section id="ft" hidden>
    <p>Qwen2.5-1.5B-Instruct was fine-tuned with LoRA on 3,544 Saudi-dialect conversations (dialogue turns plus English summaries) for 2 epochs on one T4 GPU. No GulfBench question was used for training.</p>
    <div class="grid" id="ftstats"></div>
    <p><b>Result:</b> no meaningful change in overall dialect comprehension. The adapter improves vocabulary and grammar items and loses ground on social phrases. Conversational dialect data teaches a model to <i>speak</i> the dialect; GulfBench measures whether it can map dialect onto meaning in Modern Standard Arabic, and that skill did not transfer.</p>
    <table id="ftcats"></table>
    <h2>Questions where the two models disagree</h2>
    <table id="ftdiff"></table>
  </section>

  <footer>Scores use next-token log-probabilities over the answer letters (no judge model). Models of 7B and above ran in 4-bit on Kaggle T4 GPUs.</footer>
</main>
<script>
const DATA = __DATA__;
const L = "ABCD";
const pct = x => x == null ? "-" : (x * 100).toFixed(1);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c]));
const cats = Object.keys(DATA.categories);

document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== b.dataset.tab);
});

// Leaderboard
(() => {
  let h = "<tr><th>#</th><th>Model</th><th class='num'>Circular</th><th></th><th class='num'>Standard</th>" +
    cats.map(c => `<th class='num'>${esc(DATA.categories[c])}</th>`).join("") + "</tr>";
  DATA.models.forEach((m, i) => {
    h += `<tr class="${m.finetuned ? "ft" : ""}"><td>${i + 1}</td><td>${esc(m.name)}${m.finetuned ? "<span class='tag'>fine-tuned</span>" : ""}${m.id === "random-baseline" ? "<span class='tag'>baseline</span>" : ""}</td>` +
      `<td class='num'><b>${pct(m.circular)}</b></td><td><div class='bar'><span class='c' style='width:${(m.circular || 0) * 100}%'></span></div></td>` +
      `<td class='num'>${pct(m.standard)}</td>` + cats.map(c => `<td class='num'>${pct(m.cats[c])}</td>`).join("") + "</tr>";
  });
  document.getElementById("lbt").innerHTML = h;
})();

// Explore
const real = DATA.models.filter(m => m.id !== "random-baseline");
const wrongCount = q => real.filter(m => !m.answers[q.id].ok).length;
const catSel = document.getElementById("cat"), filt = document.getElementById("filter"), qSel = document.getElementById("q");
catSel.innerHTML = "<option value='all'>All categories</option>" + cats.map(c => `<option value="${c}">${esc(DATA.categories[c])}</option>`).join("");
function refill() {
  let qs = DATA.questions.filter(q => catSel.value === "all" || q.cat === catSel.value);
  if (filt.value === "hard") qs = qs.slice().sort((a, b) => wrongCount(b) - wrongCount(a)).slice(0, 25);
  qSel.innerHTML = qs.map(q => `<option value="${q.id}">${q.id} · ${esc(q.sentence)}</option>`).join("");
  show();
}
function show() {
  const q = DATA.questions.find(x => x.id === qSel.value);
  if (!q) { document.getElementById("qview").innerHTML = ""; return; }
  let h = `<div class="card"><div class="note">${esc(DATA.categories[q.cat])} · ${q.id} · ${wrongCount(q)} of ${real.length} models wrong (standard)</div>` +
    `<div class="ar" style="margin:8px 0 12px">${esc(q.question).replace(/\n/g, "<br>")}</div><table class="opts">`;
  q.choices.forEach((c, i) => h += `<tr><td style="width:40px">${L[i]}</td><td class="ar">${esc(c)}</td><td style="width:140px">${i === q.answer ? "<span class='ok'>correct answer</span>" : ""}</td></tr>`);
  h += "</table></div><table><tr><th>Model</th><th>Picked</th><th>Standard</th><th class='num'>Circular</th></tr>";
  DATA.models.forEach(m => {
    const a = m.answers[q.id];
    h += `<tr class="${m.finetuned ? "ft" : ""}"><td>${esc(m.name)}</td><td><span class="ar" style="font-size:14px">${L[a.p]}. ${esc(q.choices[a.p])}</span></td>` +
      `<td>${a.ok ? "<span class='ok'>correct</span>" : "<span class='no'>wrong</span>"}</td><td class='num'>${a.c == null ? "-" : a.c + "/4"}</td></tr>`;
  });
  document.getElementById("qview").innerHTML = h + "</table>";
}
catSel.onchange = refill; filt.onchange = refill; qSel.onchange = show; refill();

// Fine-tuning
(() => {
  const base = DATA.models.find(m => m.id === DATA.base), ft = DATA.models.find(m => m.id === DATA.finetuned);
  if (!base || !ft) return;
  const stat = (label, b, f) => `<div class="stat"><span class="note">${label}</span><b>${pct(b)} → ${pct(f)}</b><span class="note">${f >= b ? "+" : ""}${((f - b) * 100).toFixed(1)} points</span></div>`;
  document.getElementById("ftstats").innerHTML = stat("Circular accuracy", base.circular, ft.circular) + stat("Standard accuracy", base.standard, ft.standard);
  let h = "<tr><th>Category</th><th class='num'>Base</th><th class='num'>Fine-tuned</th><th class='num'>Change</th></tr>";
  cats.forEach(c => { const d = (ft.cats[c] - base.cats[c]) * 100;
    h += `<tr><td>${esc(DATA.categories[c])}</td><td class='num'>${pct(base.cats[c])}</td><td class='num'>${pct(ft.cats[c])}</td><td class='num ${d >= 0 ? "ok" : "no"}'>${d >= 0 ? "+" : ""}${d.toFixed(1)}</td></tr>`; });
  document.getElementById("ftcats").innerHTML = h;
  let d = "<tr><th>ID</th><th>Sentence</th><th>Base</th><th>Fine-tuned</th></tr>";
  DATA.questions.forEach(q => { const a = base.answers[q.id], b = ft.answers[q.id];
    if (a.ok === b.ok) return;
    d += `<tr><td>${q.id}</td><td class="ar" style="font-size:15px">${esc(q.sentence)}</td><td>${a.ok ? "<span class='ok'>correct</span>" : "<span class='no'>wrong</span>"}</td><td>${b.ok ? "<span class='ok'>correct</span>" : "<span class='no'>wrong</span>"}</td></tr>`; });
  document.getElementById("ftdiff").innerHTML = d;
})();
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "build" / "space_static"))
    out = Path(p.parse_args().out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    data = json.dumps(collect(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (out / "index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8", newline="\n")
    shutil.copy(ROOT / "results" / "leaderboard.png", out / "leaderboard.png")
    (out / "README.md").write_text(README, encoding="utf-8", newline="\n")
    print(f"Built {out}")


if __name__ == "__main__":
    main()
