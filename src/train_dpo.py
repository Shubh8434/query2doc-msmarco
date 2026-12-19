#!/usr/bin/env python3
"""src/train_dpo.py — Stage 3 Direct Preference Optimization (Phase 6).

Trains the model with DPO on the retrieval-feedback preference pairs produced by
src/build_dpo_pairs.py (pairs.dpo.jsonl: prompt / chosen / rejected). Starts from
the SFT checkpoint: the SFT LoRA adapter is merged into the base model to form
the DPO starting point, and a fresh LoRA adapter is trained on top.

Usage:
    source scripts/activate_cslab.sh
    python -m src.build_dpo_pairs --config configs/dpo.yaml     # make pairs first
    python -m src.train_dpo       --config configs/dpo.yaml
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _models_dir() -> str:
    cache = os.environ.get("Q2D_CACHE_ROOT")
    d = os.path.join(cache, "models") if cache else "models"
    os.makedirs(d, exist_ok=True)
    return d


def _pairs_path(split_dir: str = "processed") -> str:
    cache = os.environ.get("Q2D_CACHE_ROOT", ".")
    return os.path.join(cache, "data", split_dir, "pairs.dpo.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dpo.yaml")
    args = ap.parse_args()
    cfg = _load_yaml(args.config)

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, PeftModel
    from trl import DPOConfig, DPOTrainer

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    base_model = cfg["model"]
    sft_adapter = os.path.expandvars(os.path.expanduser(cfg["sft_checkpoint"]))
    tag = cfg.get("tag", "dpo")
    lora = cfg["lora"]
    tr = cfg["train"]
    out_dir = os.path.join(_models_dir(), tag)

    pairs = _pairs_path(cfg.get("split_dir", "processed"))
    if not os.path.isfile(pairs):
        sys.stderr.write(f"ERROR: {pairs} not found. Run build_dpo_pairs.py first.\n")
        return 2
    print(f">>> base={base_model}  sft_adapter={sft_adapter}")
    print(f">>> pairs={pairs}  out={out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16

    # Start from the SFT model: load base + SFT adapter, merge so DPO begins
    # exactly where SFT left off; then train a NEW LoRA adapter on top.
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    model = PeftModel.from_pretrained(model, sft_adapter)
    model = model.merge_and_unload()

    peft_config = LoraConfig(
        r=int(lora["r"]), lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM")

    dataset = load_dataset("json", data_files=pairs, split="train")
    print(f">>> {len(dataset):,} preference pairs")

    # Version-robust config construction (trl's DPOConfig fields vary).
    desired = {
        "output_dir": out_dir,
        "num_train_epochs": float(tr["epochs"]),
        "per_device_train_batch_size": int(tr["per_device_batch_size"]),
        "gradient_accumulation_steps": int(tr["grad_accum"]),
        "learning_rate": float(tr["lr"]),
        "lr_scheduler_type": tr.get("scheduler", "cosine"),
        "beta": float(tr.get("beta", 0.1)),            # DPO strength
        "max_length": int(tr.get("max_length", 640)),
        "max_prompt_length": int(tr.get("max_prompt_length", 128)),
        "logging_steps": int(tr.get("logging_steps", 10)),
        "save_strategy": "epoch",
        "bf16": (dtype == torch.bfloat16),
        "report_to": "none",
        "seed": seed,
    }
    valid = {f.name for f in dataclasses.fields(DPOConfig)}
    kwargs = {k: v for k, v in desired.items() if k in valid}
    dropped = [k for k in desired if k not in valid]
    if dropped:
        print(f">>> note: DPOConfig in this trl version ignores: {dropped}")
    dpo_config = DPOConfig(**kwargs)

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print(">>> starting DPO ...")
    trainer.train()

    # The policy = (base + merged SFT) + DPO LoRA. Merge the DPO adapter and save
    # a FULL standalone model, so eval loads it directly (no adapter stacking).
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f">>> saved merged DPO model + tokenizer to {out_dir}")
    print(">>> eval with: python -m src.run_eval --model-config configs/eval_dpo.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
