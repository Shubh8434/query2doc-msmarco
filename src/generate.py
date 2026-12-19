#!/usr/bin/env python3
"""src/generate.py — pseudo-document generation (Phase 4+, reused by all stages).

Loads a causal LM (base model or a local SFT/DPO checkpoint) and generates a
pseudo-document per query using the verbatim Query2Doc prompt from src/prompt.py.

Decoding modes:
  * deterministic (eval): greedy, do_sample=False  -> reproducible (brief, section 3)
  * sampling (Stage 3)   : temperature/top-p sampling -> diverse DPO candidates

All generation caps output at 128 new tokens (brief, section 3).
"""
from __future__ import annotations

from dataclasses import dataclass

from .prompt import build_prompt

MAX_NEW_TOKENS = 128  # brief: cap each generated passage at 128 output tokens


@dataclass
class GenConfig:
    model: str                      # base HF id (arch + tokenizer)
    adapter: str | None = None      # optional LoRA adapter dir (SFT/DPO checkpoint)
    max_new_tokens: int = MAX_NEW_TOKENS
    # deterministic eval decoding by default
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int = 42
    dtype: str = "bfloat16"         # A6000 supports bf16


class Generator:
    """Wraps an HF causal LM + tokenizer for pseudo-document generation."""

    def __init__(self, cfg: GenConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        self.cfg = cfg
        set_seed(cfg.seed)

        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[cfg.dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # left padding so batched generation aligns at the end (decoder-only).
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model, torch_dtype=dtype)
        # Apply a LoRA adapter if given (SFT / DPO checkpoint).
        if cfg.adapter:
            from peft import PeftModel
            print(f">>> loading LoRA adapter: {cfg.adapter}")
            self.model = PeftModel.from_pretrained(self.model, cfg.adapter)
            self.model = self.model.merge_and_unload()   # fold adapter for fast inference
        self.model.to(self.device)
        self.model.eval()
        # chat template present on instruct models (Qwen2.5-*-Instruct, gemma-it)
        self.has_chat_template = self.tokenizer.chat_template is not None

    def _render(self, query_text: str) -> str:
        """Verbatim prompt, wrapped in the model's chat template if it has one."""
        prompt = build_prompt(query_text)
        if self.has_chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
        return prompt

    def generate(self, queries: list[str], *, batch_size: int = 16) -> list[str]:
        """Return one pseudo-document per input query (prompt echo stripped)."""
        import torch

        gen_kwargs = dict(
            max_new_tokens=self.cfg.max_new_tokens,
            do_sample=self.cfg.do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if self.cfg.do_sample:
            gen_kwargs.update(temperature=self.cfg.temperature, top_p=self.cfg.top_p)

        out: list[str] = []
        for i in range(0, len(queries), batch_size):
            batch = [self._render(q) for q in queries[i:i + batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True,
                                 truncation=True).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, **gen_kwargs)
            # slice off the prompt tokens so only the continuation remains
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            out.extend(t.strip() for t in texts)
        return out

    def sample_candidates(self, query_text: str, n: int, *,
                          temperature: float = 0.8, top_p: float = 0.95,
                          batch_size: int = 16) -> list[str]:
        """Stage 3 helper: draw `n` diverse pseudo-docs for one query via sampling."""
        saved = (self.cfg.do_sample, self.cfg.temperature, self.cfg.top_p)
        self.cfg.do_sample, self.cfg.temperature, self.cfg.top_p = True, temperature, top_p
        try:
            return self.generate([query_text] * n, batch_size=batch_size)
        finally:
            self.cfg.do_sample, self.cfg.temperature, self.cfg.top_p = saved
