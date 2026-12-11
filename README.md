# GulfBench

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-dataset-yellow.svg)](https://huggingface.co/datasets/DeemAlmuhanna/gulfbench)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-explorer-yellow.svg)](https://huggingface.co/spaces/DeemAlmuhanna/gulfbench)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

A benchmark for measuring how well open-weight large language models understand Gulf and Saudi Arabic dialect.

Existing Arabic evaluations focus almost entirely on Modern Standard Arabic (MSA). Everyday speech in Saudi Arabia and the wider Gulf differs from MSA in vocabulary, grammar and idiom, and many dialect words carry a different meaning in MSA. GulfBench isolates that gap with 150 multiple-choice questions, each reviewed by a native Saudi speaker.

- Dataset: [`DeemAlmuhanna/gulfbench`](https://huggingface.co/datasets/DeemAlmuhanna/gulfbench) on Hugging Face
- Interactive explorer: [`DeemAlmuhanna/gulfbench`](https://huggingface.co/spaces/DeemAlmuhanna/gulfbench) Space, with per-question results for every model
- Evaluation: log-likelihood scoring over answer letters, standard and circular, no judge model
- Models evaluated: 8 open-weight models from 0.5B to 9B parameters, plus a LoRA fine-tuning experiment

![Leaderboard](results/leaderboard.png)

## Leaderboard

Accuracy on the full test set (150 questions, 4 options each), ranked by circular accuracy.

| Rank | Model | Circular | Standard | Vocabulary | Social phrases | Grammar | Proverbs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `humain-ai/ALLaM-7B-Instruct-preview` | **92.7** | 96.0 | 97.2 | 96.7 | 100.0 | 90.3 |
| 2 | `silma-ai/SILMA-9B-Instruct-v1.0` | **79.3** | 87.3 | 87.3 | 86.7 | 94.4 | 83.9 |
| 3 | `google/gemma-2-9b-it` | **79.3** | 86.7 | 87.3 | 83.3 | 88.9 | 87.1 |
| 4 | `Qwen/Qwen2.5-7B-Instruct` | **66.7** | 81.3 | 80.3 | 76.7 | 88.9 | 83.9 |
| 5 | `Qwen/Qwen2.5-1.5B-Instruct` | **43.3** | 62.7 | 56.3 | 76.7 | 61.1 | 64.5 |
| 6 | `DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf` (LoRA, see below) | **42.0** | 64.0 | 63.4 | 63.3 | 72.2 | 61.3 |
| 7 | `Qwen/Qwen3-8B` | **39.3** | 70.0 | 67.6 | 60.0 | 72.2 | 83.9 |
| 8 | `meta-llama/Llama-3.1-8B-Instruct` | **16.7** | 48.0 | 46.5 | 33.3 | 66.7 | 54.8 |
| - | Random baseline | 0.7 | 32.7 | 35.2 | 33.3 | 38.9 | 22.6 |
| 9 | `Qwen/Qwen2.5-0.5B-Instruct` | **0.0** | 34.7 | 29.6 | 40.0 | 38.9 | 38.7 |

**Circular** asks each question four times, rotating the options so the correct answer appears under every letter, and counts it only if all four answers are correct (as in MMBench). Random guessing scores about 0.4%, and a model that always picks the same letter scores 0%. **Standard** is a single pass; random guessing scores about 25%. Category columns use the standard score.

Models of 7B parameters and above were loaded in 4-bit (bitsandbytes) on 2x NVIDIA T4. Gemma-2 and Llama-3.1 weights were loaded from the ungated `unsloth/` mirrors, which are identical to the official releases. Per-question predictions for every model are in [`results/`](results/).

With 150 questions, one question is worth about 0.7 points. Differences of a few points should not be treated as significant.

## Findings

1. **Training data matters more than scale.** ALLaM-7B, an Arabic-first model developed in Saudi Arabia, outperforms every larger model in the set, including the runner-up SILMA-9B by 13.4 points under circular evaluation. It also loses only 3.3 points from standard to circular, the smallest drop of any model.
2. **Circular evaluation exposes position bias.** Standard accuracy overstates some models by 30 points or more. Qwen3-8B drops from 70.0 to 39.3 and falls below the much smaller Qwen2.5-1.5B; it prefers option D on 36% of prompts. Qwen2.5-0.5B scores 0% because it almost only answers A or B.
3. **MSA "false friends" are the main failure mode.** Dialect words whose MSA reading differs cause most errors. In «الولد **يعيّي** ياكل» ("the boy refuses to eat"), 7 of 8 models chose the MSA sense "is tired". The same pattern appears for «لا هنت» (an expression of thanks) and the future-tense prefix «بـ» in «بروح».
4. **Newer releases do not guarantee better dialect coverage.** Qwen3-8B scores 27.4 points below Qwen2.5-7B under circular evaluation.
5. **Some scores are mostly position bias.** Llama-3.1-8B selects option A on 107 of 150 questions (74% of all circular prompts), while A is the correct answer for only 35. Its circular score is 16.7.
6. **Model-assisted question drafting produces easier items.** The second batch of 72 questions, written to be harder, was answered more accurately by most models than the first 78 (Qwen2.5-7B: 76% vs. 88%). Questions sourced from natural conversation are likely needed to increase difficulty.
7. **Conversational dialect data does not teach dialect meaning.** LoRA fine-tuning Qwen2.5-1.5B on 3,544 Saudi-dialect conversations left its circular score unchanged (43.3 to 42.0). See [Fine-tuning experiment](#fine-tuning-experiment).

### Example errors

Typical errors from `Qwen2.5-1.5B-Instruct`, where the model picks the MSA reading:

| Sentence | Correct meaning | Model prediction |
|---|---|---|
| «**أبي** أروح البحر» | أريد (I want) | والدي (my father) |
| «**تكفى** ساعدني» | أرجوك (please) | يكفي (enough) |
| «أخوي **قاعد** يذاكر» | ongoing action (is studying) | physically sitting |
| «فلان **راعي واجب**» | a generous host | a student doing homework |
| «يا **فشلة**!» | how embarrassing | failing an exam |

## Fine-tuning experiment

To test whether exposure to dialect improves comprehension, `Qwen/Qwen2.5-1.5B-Instruct` was fine-tuned with LoRA on [HeshamHaroon/saudi-dialect-conversations](https://huggingface.co/datasets/HeshamHaroon/saudi-dialect-conversations) (Apache-2.0). The adapter is published as [`DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf`](https://huggingface.co/DeemAlmuhanna/Qwen2.5-1.5B-Instruct-Gulf).

| | |
|---|---|
| Data | 3,544 conversations, used twice: as dialogue (loss on assistant turns only) and as a comprehension task (summarise in English); 7,088 examples, 6,734 train / 354 held out |
| Method | LoRA r = 16, alpha = 32, dropout 0.05 on all attention and MLP projections; 2 epochs, learning rate 2e-4, effective batch 16, max length 512, fp16 |
| Compute | 1x NVIDIA T4 on Kaggle, about 60 minutes |

| Model | Circular | Standard | Vocabulary | Social phrases | Grammar | Proverbs |
|---|---:|---:|---:|---:|---:|---:|
| Base | 43.3 | 62.7 | 56.3 | 76.7 | 61.1 | 64.5 |
| LoRA | 42.0 | 64.0 | 63.4 | 63.3 | 72.2 | 61.3 |

No GulfBench question was used for training. Nine items are everyday set phrases (for example «يعطيك العافية») that occur naturally in the training conversations; on the remaining 141 items the result is the same (circular 44.0 vs. 41.8). The overlap counts are recorded in [`finetune/results/training_stats.json`](finetune/results/training_stats.json).

The adapter changes behaviour by category but not overall comprehension. The training data teaches a model to *converse* in dialect, while GulfBench tests whether it can map dialect onto meaning in MSA. Data that pairs dialect expressions with MSA meanings, for example distilled from a stronger dialect-aware model such as ALLaM, is the more promising direction.

## Dataset

Each item presents a dialect sentence, optionally highlights a target word or phrase, and asks for its meaning. Distractors are written to be plausible: the literal or MSA reading of the target, or a meaning that fits the context.

| Category | Description | Example | Items |
|---|---|---|---:|
| `vocab` | Dialect words and loanwords | «افتح **الدريشة**» → النافذة | 71 |
| `phrase` | Greetings, thanks and social formulas | «**لا هنت**» → expression of thanks | 30 |
| `grammar` | Tense, negation, aspect and pronoun markers | «**ب**روح السوق» → future tense | 18 |
| `idiom` | Proverbs and idiomatic expressions | «اللي ما يعرف الصقر يشويه» | 31 |

Schema of [`data/questions.jsonl`](data/questions.jsonl):

```json
{
  "id": "v004",
  "category": "vocab",
  "sentence": "أبي أروح البحر",
  "target": "أبي",
  "correct": "أريد",
  "distractors": ["والدي", "أستطيع", "يجب أن"],
  "status": "reviewed"
}
```

Load from the Hugging Face Hub:

```python
from datasets import load_dataset

ds = load_dataset("DeemAlmuhanna/gulfbench", split="test")
```

## Evaluation method

1. The correct answer and its three distractors are shuffled into options A-D. The shuffle is seeded with a hash of the item id, so every model sees the same order and the correct letter is evenly distributed.
2. The prompt is rendered with the model's chat template (thinking disabled where supported) and ends with an answer cue.
3. The model's next-token log-probabilities are read for each letter, taking the maximum over the `"A"` and `" A"` token variants.
4. The highest-scoring letter is the prediction. Ties resolve to the earliest letter.

5. With `--circular`, the item is asked three more times with the options rotated, and counts as correct only if all four predictions are right. The first pass is the standard result.

This follows the log-likelihood approach used by MMLU-style evaluations, with circular evaluation as in MMBench. It needs no answer parsing or judge model, and results are deterministic.

## Reproducing the results

### Local (CPU, small models)

```bash
pip install -e ".[models,report,dev]"

gulfbench validate                                         # schema and integrity checks
gulfbench run --model random                               # random baseline
gulfbench run --model Qwen/Qwen2.5-1.5B-Instruct --device cpu --circular
gulfbench report                                           # writes results/leaderboard.{md,png}
pytest
```

### Kaggle (GPU, all models)

The 7-9B models need a GPU. The Kaggle runner packages the code as a private dataset and runs every model on Kaggle's free 2x T4 instance. A phone-verified Kaggle account is required for GPU access.

```bash
kaggle auth login
python kaggle/make_kaggle.py --user <kaggle-username>

cd kaggle/build/code && kaggle datasets create -p . -r zip && cd -
cd kaggle/build/gulfbench-run && kaggle kernels push -p . --accelerator NvidiaTeslaT4 && cd -

kaggle kernels status <kaggle-username>/gulfbench-run
kaggle kernels output <kaggle-username>/gulfbench-run -p results_kaggle
```

To repeat the fine-tuning experiment, build with `python kaggle/make_kaggle.py --user <kaggle-username> --finetune` and push `kaggle/build/gulfbench-finetune` the same way. It trains the adapter with [`finetune/train_lora.py`](finetune/train_lora.py), then scores the base and fine-tuned models.

Models of 7B and above are loaded in 4-bit, and each model's weights are deleted after scoring to stay within the instance's disk quota. A Google Colab version is available in [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb).

## Repository structure

```
data/questions.jsonl     benchmark items
src/gulfbench/
  data.py                loading, validation, shuffling, prompt formatting
  scoring.py             evaluation loop and accuracy summaries
  models.py              Hugging Face scorer and random baseline
  report.py              leaderboard table and chart
  cli.py                 command-line interface
results/                 per-model predictions and leaderboard
finetune/train_lora.py   LoRA fine-tuning script
finetune/results/        training statistics for the published adapter
space/                   Hugging Face Space builder (static explorer) and a Gradio demo
kaggle/make_kaggle.py    Kaggle dataset and notebook builder
notebooks/               Google Colab runner
tests/                   unit tests
```

## Limitations

- The test set is small (150 items), so confidence intervals are wide.
- Coverage leans toward Saudi usage; other Gulf varieties (Emirati, Kuwaiti, Bahraini, Qatari, Omani) are underrepresented.
- Items were drafted with model assistance before native-speaker review and tend to be more formulaic than natural speech.
- Multiple-choice recognition measures understanding of meaning, not the ability to produce natural dialect.

## Citation

```bibtex
@misc{almuhanna2026gulfbench,
  title        = {GulfBench: Evaluating Open LLMs on Gulf and Saudi Arabic Dialect},
  author       = {Almuhanna, Deem},
  year         = {2026},
  howpublished = {\url{https://github.com/Deemmuhannah/gulfbench}}
}
```

## License

Code is released under the [MIT License](LICENSE). The dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
