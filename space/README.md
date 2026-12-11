---
title: GulfBench
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
short_description: How well do open LLMs understand Gulf and Saudi Arabic?
datasets:
- DeemAlmuhanna/gulfbench
models:
- Qwen/Qwen2.5-1.5B-Instruct
- DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf
---

# GulfBench demo

Interactive leaderboard and per-question results for [GulfBench](https://github.com/Deemmuhannah/gulfbench), a benchmark of Gulf and Saudi Arabic dialect understanding, plus a live before-and-after comparison of Qwen2.5-1.5B-Instruct and its LoRA fine-tune on Saudi dialect.
