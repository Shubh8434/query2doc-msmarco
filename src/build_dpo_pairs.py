#!/usr/bin/env python3
"""src/build_dpo_pairs.py — Stage 3 preference pairs via retrieval feedback.

Starting from the SFT checkpoint, for each DPO query (drawn from the DPO split,
disjoint from SFT and eval):
  1. sample N candidate pseudo-documents (sampling, for diversity);
  2. Query2Doc-reformulate each: (query x 5) + candidate;
  3. run BM25 for each candidate (in-process LuceneSearcher, index loaded once);
  4. score each candidate by the RECIPROCAL RANK of the known relevant passage.

PREFERENCE CRITERION (stated explicitly, per the brief):
  score(candidate) = 1 / rank(gold passage)   if gold is in the top-k BM25 hits
                   = 0                          otherwise
  chosen   = candidate with the HIGHEST reciprocal rank
  rejected = candidate with the LOWEST  reciprocal rank
Higher reciprocal rank = the gold passage was retrieved nearer the top, i.e.
stronger retrieval, so that candidate is the preferred (chosen) response.

DEGENERATE-CASE HANDLING (stated explicitly, per the brief):
  * ALL candidates tie (identical reciprocal rank) — including the cases where
    NONE retrieve the gold passage (all score 0) or ALL retrieve it equally well
    — provide no usable preference signal, so the query is SKIPPED.
  * Otherwise a pair is formed from the best vs. the worst candidate. This
    covers "some succeed, some fail" and "all succeed but at different ranks".

Output: pairs.dpo.jsonl, one line per kept query:
  {prompt, chosen, rejected, rr_chosen, rr_rejected, qid}
plus dpo_pairs.meta.json with kept/skipped counts.

Usage:
    source scripts/activate_cslab.sh
    python -m src.build_dpo_pairs --config configs/dpo.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .generate import GenConfig, Generator
from .prompt import reformulate
from . import retrieval


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _data_path(rel: str) -> str:
    d = os.environ.get("Q2D_DATA_DIR")
    if not d:
        sys.stderr.write("ERROR: Q2D_DATA_DIR unset. source scripts/activate_cslab.sh\n")
        sys.exit(2)
    return os.path.join(d, rel)


def _read_queries(path: str) -> list[tuple[str, str]]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rows.append((parts[0], parts[1]))
    return rows


def _read_gold(path: str) -> dict[str, str]:
    """qid -> one gold passage_id (first judged relevant passage)."""
    gold: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 4 and parts[0] not in gold:
                gold[parts[0]] = parts[2]
    return gold


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dpo.yaml")
    args = ap.parse_args()
    cfg = _load_yaml(args.config)

    base_model = cfg["model"]
    sft_adapter = os.path.expandvars(os.path.expanduser(cfg["sft_checkpoint"]))
    n_cand = int(cfg["pairs"]["n_candidates"])
    n_queries = int(cfg["pairs"]["num_queries"])
    temperature = float(cfg["pairs"].get("temperature", 0.9))
    top_p = float(cfg["pairs"].get("top_p", 0.95))
    topk = int(cfg["pairs"].get("rank_cutoff", 100))
    seed = int(cfg.get("seed", 42))

    split_dir = cfg.get("split_dir", "processed")   # 'processed_smoke' for smoke tests
    out_dir = os.path.join(
        os.environ.get("Q2D_CACHE_ROOT", "."), "data", split_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "pairs.dpo.jsonl")

    queries = _read_queries(_data_path(f"{split_dir}/queries.dpo.tsv"))[:n_queries]
    gold = _read_gold(_data_path(f"{split_dir}/qrels.dpo.tsv"))
    print(f">>> DPO queries: {len(queries)} (cap {n_queries}), N candidates: {n_cand}")
    print(f">>> preference: reciprocal rank of gold passage (top-{topk}); skip on tie")

    # SFT model in sampling mode (diverse candidates).
    gen = Generator(GenConfig(
        model=base_model, adapter=sft_adapter,
        do_sample=True, temperature=temperature, top_p=top_p, seed=seed))

    kept = skipped = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for n, (qid, qtext) in enumerate(queries):
            gold_pid = gold.get(qid)
            if not gold_pid:
                skipped += 1
                continue

            cands = gen.sample_candidates(qtext, n_cand,
                                          temperature=temperature, top_p=top_p)
            scored = []
            for c in cands:
                rq = reformulate(qtext, c)
                rr = retrieval.reciprocal_rank(rq, gold_pid, k=topk)
                scored.append((rr, c))

            rrs = [s for s, _ in scored]
            # Degenerate: all candidates tie (incl. all-0 / all-equal) -> skip.
            if max(rrs) == min(rrs):
                skipped += 1
            else:
                best = max(scored, key=lambda x: x[0])
                worst = min(scored, key=lambda x: x[0])
                # prompt = the plain query text; chosen/rejected are the pseudo-docs.
                # (DPO learns to prefer the stronger-retrieving generation.)
                from .prompt import build_prompt
                prompt = build_prompt(qtext)
                out.write(json.dumps({
                    "qid": qid, "prompt": prompt,
                    "chosen": best[1], "rejected": worst[1],
                    "rr_chosen": best[0], "rr_rejected": worst[0],
                }) + "\n")
                kept += 1

            if (n + 1) % 100 == 0:
                print(f"    {n+1}/{len(queries)} processed | kept={kept} skipped={skipped}")

    meta = {"kept": kept, "skipped": skipped, "num_queries": len(queries),
            "n_candidates": n_cand, "temperature": temperature, "top_p": top_p,
            "rank_cutoff": topk, "criterion": "reciprocal_rank", "seed": seed}
    with open(os.path.join(out_dir, "dpo_pairs.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f">>> done. kept {kept} preference pairs, skipped {skipped} (no usable signal)")
    print(f">>> wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
