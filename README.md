# GulfBench 🇸🇦

**Do open AI models actually understand Gulf Arabic dialect?**

Most Arabic benchmarks test Modern Standard Arabic (فصحى), the Arabic of news and books. Real people in Saudi Arabia and the Gulf talk differently: «وش تبي؟», «تكفى», «يعطيك العافية». GulfBench measures how well free, open-weight language models understand that everyday dialect.

![leaderboard](results/leaderboard.png)

## Results

150 questions, 4 choices each.

| Rank | Model | Overall | Vocabulary | Social phrases | Grammar | Proverbs |
|---|---|---|---|---|---|---|
| 1 | ALLaM-7B (Saudi) | **96.0%** | 97% | 97% | 100% | 90% |
| 2 | SILMA-9B (Arabic-tuned) | **87.3%** | 87% | 87% | 94% | 84% |
| 3 | Gemma-2-9B | **86.7%** | 87% | 83% | 89% | 87% |
| 4 | Qwen2.5-7B | **81.3%** | 80% | 77% | 89% | 84% |
| 5 | Qwen3-8B | **70.0%** | 68% | 60% | 72% | 84% |
| 6 | Qwen2.5-1.5B | **62.7%** | 56% | 77% | 61% | 65% |
| 7 | Llama-3.1-8B | **48.0%** | 47% | 33% | 67% | 55% |
| 8 | Qwen2.5-0.5B | **34.7%** | 30% | 40% | 39% | 39% |
| – | Random guessing | 32.7% | | | | |

## What we learned

1. **The model built for Saudi Arabic wins clearly.** ALLaM-7B scored 96%, ahead of bigger general models. For dialect, *what* a model was trained on matters more than its size.
2. **The ranking held when the test doubled.** Going from 78 to 150 questions left the order of models unchanged, which suggests the ranking is real and not noise.
3. **Gulf words that mean something else in Standard Arabic are the hardest.** 7 of 8 models thought «الولد **يعيّي** ياكل» meant *he's tired*, not *he refuses*. 7 of 8 also missed «لا هنت» (thanks) and the future «بـ» in «بروح».
4. **Newer isn't always better.** Qwen3-8B scored 11 points below the older Qwen2.5-7B.
5. **Llama-3.1-8B mostly guesses.** It chose "A" on 107 of 150 questions, so its score reflects position bias more than understanding.
6. **AI-written questions are easier than they look.** The 72 newer questions, drafted to be harder, were actually *easier* for most models (Qwen2.5-7B: 76% on the first 78, 88% on the new 72). Questions written by native speakers from real conversations are the next step.

### Models fall for "false friends"

Weaker models read dialect words as a similar-looking Standard Arabic word. Qwen2.5-1.5B got these wrong:

| Dialect | Real meaning | Model thought it meant |
|---|---|---|
| «**أبي** أروح البحر» | أريد (I want) | والدي (my father) |
| «**تكفى** ساعدني» | أرجوك (please) | يكفي (enough) |
| «أخوي **قاعد** يذاكر» | is studying right now | is sitting on a chair |
| «فلان **راعي واجب**» | generous host | a student doing homework |
| «يا **فشلة**!» | how embarrassing | failing an exam |

> ⚠️ Early version: 150 questions, of which 78 are reviewed by a native speaker and 72 are still drafts. The 7–9B models ran in 4-bit on Kaggle's free GPUs. Each question is worth about 0.7 points, so gaps of a few points aren't meaningful.

## What's in the benchmark

Each question gives a dialect sentence and asks what it means, with 4 choices. The wrong choices are designed as traps: the literal or Standard Arabic reading, or a plausible guess.

| Category | Example | Count |
|---|---|---|
| Vocabulary | «افتح **الدريشة**» → النافذة | 71 |
| Social phrases | «**لا هنت**» → expression of thanks | 30 |
| Grammar | «**ب**روح السوق» → future tense | 18 |
| Proverbs | «اللي ما يعرف الصقر يشويه» | 31 |

The questions live in [`data/questions.jsonl`](data/questions.jsonl). The answer order is shuffled with a fixed seed, so each letter is correct about a quarter of the time.

## How models are graded

There's no AI judge and no answer parsing. For each question the model reads the prompt, and we compare the probability it gives to the next token being `A`, `B`, `C` or `D`. The most likely letter is its answer. This is the standard approach used by benchmarks like MMLU: it's cheap, fair across models, and fully reproducible.

## Models

All free and open-weight:

| Model | Why it's included |
|---|---|
| ALLaM-7B | Built in Saudi Arabia, Arabic-first |
| SILMA-9B | Arabic-tuned Gemma 2 |
| Qwen3-8B, Qwen2.5-7B | Strong multilingual models |
| Llama-3.1-8B, Gemma-2-9B | Popular general-purpose models |
| Qwen2.5-0.5B / 1.5B | Small enough to run on a laptop |

## Run it yourself

On a laptop (small models, CPU):

```bash
pip install -e ".[models,report]"
gulfbench validate                                  # check the question file
gulfbench run --model random                        # baseline
gulfbench run --model Qwen/Qwen2.5-1.5B-Instruct --device cpu
gulfbench report                                    # leaderboard + chart
```

For the 7–9B models, use Kaggle's free GPUs (2× T4). One-time setup: make a Kaggle account, verify your phone number (Kaggle requires it for GPUs), then `kaggle auth login`. After that:

```bash
python kaggle/make_kaggle.py --user YOUR_KAGGLE_USERNAME
kaggle datasets create -p kaggle/build/code -r zip           # upload the code (private)
kaggle kernels push -p kaggle/build/kernel --accelerator NvidiaTeslaT4
kaggle kernels status YOUR_KAGGLE_USERNAME/gulfbench-run      # wait for "complete"
kaggle kernels output YOUR_KAGGLE_USERNAME/gulfbench-run -p .  # downloads results/
```

The notebook runs every model in 4-bit and deletes each download afterwards, so disk space never runs out. There's also a Google Colab version: [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb).

## Roadmap

- [ ] Native-speaker review of all questions (currently marked `draft`)
- [x] Grow to 150 questions
- [ ] Grow to 300 questions, written from real conversations
- [x] Run the full model line-up (Kaggle, free GPU)
- [ ] Circular evaluation (shuffle the choices and re-ask) to separate knowledge from letter bias
- [ ] Publish the dataset on Hugging Face
- [ ] Add a "explain in your own words" test, to see if models understand beyond multiple choice

## License

Code: MIT. Questions: CC BY 4.0.
