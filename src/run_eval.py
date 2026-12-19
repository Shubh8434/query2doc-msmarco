#!/usr/bin/env python3
"""src/run_eval.py — end-to-end eval driver for ONE configuration (Phase 4+).

Pipeline (identical for zero-shot / SFT / SFT+DPO — only the model changes):
  1. load TREC DL 2019 queries (pyserini get_topics 'dl19-passage')
  2. generate one pseudo-document per query (deterministic, 128-token cap)
  3. Query2Doc reformulation: (query x 5) + pseudo-doc
  4. write the topics TSV (<qid>\\t<reformulated_query>)
  5. BM25 search (msmarco-v1-passage, k1=0.9 b=0.4, depth 1000)
  6. trec_eval: MAP (-l 2), nDCG@10 (graded), Recall@1000 (-l 2)

Artifacts saved under $Q2D_RUNS_DIR/<tag>/ (scratch):
  pseudodocs.jsonl   {qid, query, pseudo_doc, reformulated}
  topics.tsv         the reformulated topics used for retrieval
  run.txt            the BM25 run (depth 1000)
  metrics.json       {map, ndcg_cut_10, recall_1000} + config provenance

Usage:
    source scripts/activate_cslab.sh
    python -m src.run_eval --model-config configs/zeroshot.yaml --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .generate import GenConfig, Generator
from .prompt import reformulate, write_topics_tsv
from . import retrieval


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _runs_dir() -> str:
    # prefer a scratch runs dir; fall back to repo ./runs
    d = os.environ.get("Q2D_RUNS_DIR")
    if not d:
        cache = os.environ.get("Q2D_CACHE_ROOT")
        d = os.path.join(cache, "runs") if cache else "runs"
    os.makedirs(d, exist_ok=True)
    return d


def _load_dl19_queries() -> list[tuple[str, str]]:
    """Return [(qid, query_text), ...] for the DL19 passage task."""
    from pyserini.search import get_topics
    topics = get_topics("dl19-passage")
    rows = []
    for qid, fields in topics.items():
        # pyserini topics store the text under 'title'
        text = fields.get("title") or fields.get("raw") or ""
        rows.append((str(qid), text))
    rows.sort(key=lambda r: int(r[0]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg = _load_yaml(args.model_config)
    tag = cfg.get("tag", "run")
    model = os.path.expandvars(os.path.expanduser(cfg["model"]))
    checkpoint = cfg.get("checkpoint")  # None => zero-shot base; else LoRA adapter dir
    if checkpoint:
        checkpoint = os.path.expandvars(os.path.expanduser(checkpoint))
    dec = cfg.get("decode", {})

    out_dir = os.path.join(_runs_dir(), tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f">>> config: {args.model_config}  tag={tag}")
    print(f">>> model: {checkpoint or model}  (checkpoint={'yes' if checkpoint else 'no'})")
    print(f">>> output dir: {out_dir}")

    # 1) queries
    queries = _load_dl19_queries()
    print(f">>> DL19 queries: {len(queries)}")

    # 2) generation (deterministic by default; config can override)
    gcfg = GenConfig(
        model=model,
        adapter=checkpoint,          # None for zero-shot; LoRA adapter dir otherwise
        max_new_tokens=int(dec.get("max_new_tokens", 128)),
        do_sample=bool(dec.get("do_sample", False)),
        temperature=float(dec.get("temperature", 1.0)),
        top_p=float(dec.get("top_p", 1.0)),
        seed=int(cfg.get("seed", 42)),
        dtype=dec.get("dtype", "bfloat16"),
    )
    print(f">>> decoding: do_sample={gcfg.do_sample} "
          f"max_new_tokens={gcfg.max_new_tokens} "
          f"temp={gcfg.temperature} top_p={gcfg.top_p} seed={gcfg.seed}")
    gen = Generator(gcfg)
    pseudo_docs = gen.generate([q for _, q in queries], batch_size=args.batch_size)

    # 3) reformulate + 4) write topics
    reformulated: dict[str, str] = {}
    pseudo_path = os.path.join(out_dir, "pseudodocs.jsonl")
    with open(pseudo_path, "w", encoding="utf-8") as pf:
        for (qid, qtext), pdoc in zip(queries, pseudo_docs):
            rq = reformulate(qtext, pdoc)
            reformulated[qid] = rq
            pf.write(json.dumps(
                {"qid": qid, "query": qtext, "pseudo_doc": pdoc, "reformulated": rq}) + "\n")

    topics_path = os.path.join(out_dir, "topics.tsv")
    n = write_topics_tsv(topics_path, reformulated)
    print(f">>> wrote {n} reformulated topics -> {topics_path}")

    # 5) BM25 + 6) eval
    run_path = os.path.join(out_dir, "run.txt")
    retrieval.run_bm25(topics_path, run_path, threads=args.threads)
    metrics = retrieval.evaluate(run_path)

    result = {
        "tag": tag,
        "model": model,
        "checkpoint": checkpoint,
        "decode": {
            "do_sample": gcfg.do_sample, "max_new_tokens": gcfg.max_new_tokens,
            "temperature": gcfg.temperature, "top_p": gcfg.top_p, "seed": gcfg.seed,
        },
        "num_queries": len(queries),
        "metrics": metrics,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n================ RESULTS ================")
    print(f"  config     : {tag}")
    print(f"  MAP        : {metrics['map']:.4f}")
    print(f"  nDCG@10    : {metrics['ndcg_cut_10']:.4f}")
    print(f"  Recall@1000: {metrics['recall_1000']:.4f}")
    print("=========================================")
    print(f">>> saved: {os.path.join(out_dir, 'metrics.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
