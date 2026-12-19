#!/usr/bin/env python3
"""src/train_sft.py — Stage 2 supervised fine-tuning with LoRA (Phase 5).

Fine-tunes the base model so that, given the verbatim Query2Doc prompt for a
query, it generates the query's judged-relevant passage. Training wraps the
input in the SAME prompt template used at inference (brief: "Wrap the training
input in the same prompt template used at inference, so that training and
generation are consistent").

We build a prompt/completion dataset:
  prompt     = chat-template( verbatim build_prompt(query) )   [with gen prompt]
  completion = relevant passage text (+ EOS)
and let TRL's SFTTrainer compute loss ONLY on the completion (completion_only_loss),
so the model is trained to produce passage-style text, not to echo the prompt.

LoRA (via peft) keeps this cheap on a single GPU. Adapter + tokenizer are saved
to $Q2D_CACHE_ROOT/models/<tag> (scratch).

Usage:
    source scripts/activate_cslab.sh
    python -m src.train_sft --config configs/sft.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

from .prompt import build_prompt


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _models_dir() -> str:
    cache = os.environ.get("Q2D_CACHE_ROOT")
    d = os.path.join(cache, "models") if cache else "models"
    os.makedirs(d, exist_ok=True)
    return d


def _data_path(rel: str) -> str:
    data_dir = os.environ.get("Q2D_DATA_DIR")
    if not data_dir:
        sys.stderr.write("ERROR: Q2D_DATA_DIR unset. source scripts/activate_cslab.sh\n")
        sys.exit(2)
    return os.path.join(data_dir, rel)


def _build_dataset(pairs_path: str, tokenizer, max_examples: int):
    """pairs.sft.tsv: qid \\t query \\t pid \\t passage_text -> prompt/completion.

    prompt is the verbatim Query2Doc prompt rendered through the chat template
    (with the generation prompt appended), so training matches inference exactly.
    """
    from datasets import Dataset

    prompts, completions = [], []
    with open(pairs_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                continue
            _qid, query, _pid, passage = parts
            raw_prompt = build_prompt(query)
            if tokenizer.chat_template is not None:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False, add_generation_prompt=True)
            else:
                prompt = raw_prompt
            prompts.append(prompt)
            completions.append(" " + passage.strip())
            if max_examples and len(prompts) >= max_examples:
                break
    print(f">>> built {len(prompts):,} prompt/completion examples")
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft.yaml")
    args = ap.parse_args()
    cfg = _load_yaml(args.config)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    base_model = cfg["model"]
    tag = cfg.get("tag", "sft")
    lora = cfg["lora"]
    tr = cfg["train"]
    max_examples = int(cfg.get("max_train", 0))

    out_dir = os.path.join(_models_dir(), tag)
    pairs_path = _data_path(cfg.get("pairs", "processed/pairs.sft.tsv"))
    print(f">>> base model: {base_model}")
    print(f">>> pairs: {pairs_path}")
    print(f">>> output adapter dir: {out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)

    peft_config = LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=lora["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = _build_dataset(pairs_path, tokenizer, max_examples)

    # Build SFTConfig defensively: trl's SFTConfig fields vary across versions
    # (e.g. max_length vs max_seq_length; warmup_ratio presence). We pass only
    # the kwargs the installed SFTConfig actually accepts, so this survives
    # version drift instead of crashing on an unknown argument.
    import dataclasses
    desired = {
        "output_dir": out_dir,
        "num_train_epochs": float(tr["epochs"]),
        "per_device_train_batch_size": int(tr["per_device_batch_size"]),
        "gradient_accumulation_steps": int(tr["grad_accum"]),
        "learning_rate": float(tr["lr"]),
        "lr_scheduler_type": tr.get("scheduler", "cosine"),
        "warmup_ratio": float(tr.get("warmup_ratio", 0.03)),
        # seq-length kwarg was renamed across versions; include both candidates
        "max_length": int(tr.get("max_seq_len", 512)),
        "max_seq_length": int(tr.get("max_seq_len", 512)),
        "logging_steps": int(tr.get("logging_steps", 50)),
        "save_strategy": "epoch",
        "bf16": (dtype == torch.bfloat16),
        "completion_only_loss": True,   # loss only on the passage, not the prompt
        "report_to": "none",
        "seed": seed,
    }
    valid = {f.name for f in dataclasses.fields(SFTConfig)}
    kwargs = {k: v for k, v in desired.items() if k in valid}
    dropped = [k for k in desired if k not in valid]
    if dropped:
        print(f">>> note: SFTConfig in this trl version ignores: {dropped}")
    sft_config = SFTConfig(**kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    print(">>> starting SFT ...")
    trainer.train()

    trainer.save_model(out_dir)         # saves LoRA adapter
    tokenizer.save_pretrained(out_dir)
    print(f">>> saved SFT adapter + tokenizer to {out_dir}")
    print(f">>> eval with: python -m src.run_eval --model-config configs/eval_sft.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
