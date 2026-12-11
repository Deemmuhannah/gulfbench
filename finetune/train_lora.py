"""Fine-tune a small instruct model on Saudi dialect with LoRA.

Training data: HeshamHaroon/saudi-dialect-conversations (Apache-2.0), 3,545 Saudi-dialect
conversations, each with an English summary. Every conversation becomes two examples:

  1. dialogue      the model learns to reply in Saudi dialect (loss on assistant turns only)
  2. comprehension the model reads a dialect conversation and summarises it in English,
                   which forces it to map dialect onto meaning

No GulfBench question is used for training. Some GulfBench items are everyday set phrases
(for example «يعطيك العافية») that naturally appear inside these conversations. Those items
are recorded in training_stats.json as `benchmark_items_in_training_text`, and results are
reported both on all items and on the items that never appear in the training text.

Usage (GPU):
  python finetune/train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --out adapter
Smoke test (CPU, a few steps):
  python finetune/train_lora.py --base Qwen/Qwen2.5-0.5B-Instruct --out /tmp/a --max-steps 2 --limit 16
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gulfbench.data import DEFAULT_PATH, read_jsonl  # noqa: E402

DATASET = "HeshamHaroon/saudi-dialect-conversations"
SYSTEM = "أنت مساعد سعودي تفهم اللهجة السعودية والخليجية وتتكلم بها بطلاقة."
SUMMARY_PROMPT = "اقرأ المحادثة التالية باللهجة السعودية ثم لخّص معناها باللغة الإنجليزية في جملة أو جملتين.\n\n{dialogue}"


def normalize(text: str) -> str:
    text = re.sub(r"[ً-ْـ]", "", text)  # diacritics and tatweel
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def benchmark_sentences() -> dict[str, str]:
    return {r["id"]: normalize(r["sentence"].lstrip("- ")) for r in read_jsonl(DEFAULT_PATH)}


def clean_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    # Chat templates expect user/assistant turns to alternate, starting with the user.
    if not out or out[0]["role"] != "user":
        return []
    for a, b in zip(out, out[1:]):
        if a["role"] == b["role"]:
            return []
    return out


def build_examples(limit: int | None, seed: int) -> tuple[list[list[dict]], dict]:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")
    bench = benchmark_sentences()
    examples, dropped_format, seen = [], 0, {}
    for row in ds:
        msgs = clean_messages(row["messages"])
        if not msgs:
            dropped_format += 1
            continue
        joined = normalize(" ".join(m["content"] for m in msgs))
        for item_id, sentence in bench.items():
            if sentence and sentence in joined:
                seen[item_id] = seen.get(item_id, 0) + 1
        examples.append([{"role": "system", "content": SYSTEM}] + msgs)
        summary = (row.get("english_summary") or "").strip()
        if summary:
            dialogue = "\n".join(("أ: " if m["role"] == "user" else "ب: ") + m["content"] for m in msgs)
            examples.append(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": SUMMARY_PROMPT.format(dialogue=dialogue)},
                    {"role": "assistant", "content": summary},
                ]
            )
    random.Random(seed).shuffle(examples)
    if limit:
        examples = examples[:limit]
    stats = {
        "source_conversations": len(ds),
        "dropped_bad_format": dropped_format,
        "benchmark_items_in_training_text": dict(sorted(seen.items())),
        "training_examples": len(examples),
    }
    return examples, stats


def tokenize(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Tokens for the whole chat, with labels only on assistant replies."""
    ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    labels = [-100] * len(ids)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True)
        end = tokenizer.apply_chat_template(messages[: i + 1], tokenize=True)
        if hasattr(start, "keys"):
            start, end = start["input_ids"], end["input_ids"]
        for j in range(len(start), min(len(end), len(ids))):
            labels[j] = ids[j]
    ids, labels = ids[:max_len], labels[:max_len]
    if all(l == -100 for l in labels):
        return None
    return {"input_ids": ids, "labels": labels}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="adapter")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=0, help="use only N examples (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    torch.manual_seed(args.seed)
    gpu = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples, stats = build_examples(args.limit or None, args.seed)
    rows = [t for t in (tokenize(tokenizer, ex, args.max_len) for ex in examples) if t]
    n_eval = max(1, len(rows) // 20)
    train_rows, eval_rows = rows[n_eval:], rows[:n_eval]
    stats.update(train=len(train_rows), eval=len(eval_rows))
    print(json.dumps(stats, indent=1), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float16 if gpu else torch.float32, device_map={"": 0} if gpu else None
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    # Keep the trainable LoRA weights in fp32 so mixed-precision training can unscale them.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.print_trainable_parameters()

    def collate(batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [tokenizer.pad_token_id] * (width - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (width - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(Path(args.out) / "checkpoints"),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=20,
            weight_decay=0.0,
            logging_steps=10,
            eval_strategy="steps" if args.max_steps < 0 else "no",
            eval_steps=100,
            save_strategy="no",
            fp16=gpu,
            report_to=[],
            remove_unused_columns=False,
            seed=args.seed,
        ),
        train_dataset=train_rows,
        eval_dataset=eval_rows,
        data_collator=collate,
    )
    result = trainer.train()
    metrics = {"train_loss": result.training_loss}
    if eval_rows:
        metrics.update(trainer.evaluate())
    print(json.dumps(metrics, indent=1), flush=True)

    out = Path(args.out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "training_stats.json").write_text(
        json.dumps({"base": args.base, "dataset": DATASET, "args": vars(args), **stats, **metrics}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved adapter to {out}")


if __name__ == "__main__":
    main()
