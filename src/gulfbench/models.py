"""Scorers backed by real models.

HFScorer reads the model's next-token probabilities right after the prompt and compares
the letters A-D. This is the standard way to grade multiple choice (as in MMLU): no text
generation, no answer parsing, and it works the same for every model.
"""

from __future__ import annotations

import random

from .data import LETTERS

# The default line-up: free, open-weight models. Llama and Gemma come from unsloth's
# ungated copies of the official weights, so no Hugging Face token is needed.
DEFAULT_MODELS = [
    "humain-ai/ALLaM-7B-Instruct-preview",  # Saudi Arabic-first model
    "silma-ai/SILMA-9B-Instruct-v1.0",  # Arabic-tuned Gemma 2
    "Qwen/Qwen3-8B",
    "Qwen/Qwen2.5-7B-Instruct",
    "unsloth/Llama-3.1-8B-Instruct",  # same weights as meta-llama/Llama-3.1-8B-Instruct
    "unsloth/gemma-2-9b-it",  # same weights as google/gemma-2-9b-it
    "Qwen/Qwen2.5-1.5B-Instruct",  # small: runs on a laptop CPU
    "Qwen/Qwen2.5-0.5B-Instruct",  # small: runs on a laptop CPU
]


class RandomScorer:
    """Guesses at random. Its accuracy (~25%) is the floor every real model must beat."""

    name = "random-baseline"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, prompt: str) -> dict[str, float]:
        return {letter: self.rng.random() for letter in LETTERS}


class HFScorer:
    def __init__(self, model_id: str, load_in_4bit: bool = False, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        kwargs: dict = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            )
            kwargs["device_map"] = "auto"
        elif torch.cuda.is_available() and device != "cpu":
            kwargs["dtype"] = torch.float16
            kwargs["device_map"] = "auto"
        else:
            kwargs["dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.letter_ids = self._letter_token_ids()

    @classmethod
    def from_loaded(cls, model, tokenizer, name: str) -> "HFScorer":
        """Wrap a model that is already loaded (for example a PEFT model in the demo app)."""
        import torch

        self = cls.__new__(cls)
        self.name, self.torch, self.model, self.tokenizer = name, torch, model, tokenizer
        self.letter_ids = self._letter_token_ids()
        return self

    def _letter_token_ids(self) -> dict[str, list[int]]:
        """Each letter can be one of several tokens ("A" or " A"); score them all."""
        ids: dict[str, list[int]] = {}
        for letter in LETTERS:
            variants = set()
            for text in (letter, " " + letter):
                toks = self.tokenizer.encode(text, add_special_tokens=False)
                if toks:
                    variants.add(toks[0] if len(toks) == 1 else toks[-1])
            ids[letter] = sorted(variants)
        return ids

    def _render(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt

    def __call__(self, prompt: str) -> dict[str, float]:
        torch = self.torch
        text = self._render(prompt)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        return {letter: max(logprobs[i].item() for i in ids) for letter, ids in self.letter_ids.items()}
