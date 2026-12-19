#!/usr/bin/env python3
"""src/retrieval.py — Pyserini BM25 search + trec_eval wrappers (Phase 3).

Wraps the exact reference commands from the brief's Appendix A so every
configuration (zero-shot, SFT, SFT+DPO) is scored identically.

BM25 run (Appendix A):
    python -m pyserini.search.lucene \\
      --threads 16 --batch-size 128 \\
      --index msmarco-v1-passage \\
      --topics <reformulated_queries.tsv> \\
      --output <run.txt> \\
      --bm25 --k1 0.9 --b 0.4

Evaluation (Appendix A) — note the deliberate asymmetry:
    MAP          : trec_eval -c -l 2 -m map          dl19-passage <run>
    nDCG@10      : trec_eval -c    -m ndcg_cut.10    dl19-passage <run>   (graded)
    Recall@1000  : trec_eval -c -l 2 -m recall.1000  dl19-passage <run>
MAP and Recall binarize graded judgments at relevance grade >= 2 (-l 2);
nDCG@10 uses the graded judgments directly.
"""
from __future__ import annotations

import re
import subprocess
import sys

INDEX = "msmarco-v1-passage"
QRELS = "dl19-passage"
K1 = 0.9
B = 0.4
DEPTH = 1000


def run_bm25(topics_tsv: str, out_run: str, *, threads: int = 16,
             batch_size: int = 128) -> str:
    """Run BM25 over a reformulated topics file; returns the run-file path.

    Flags mirror Appendix A exactly (index, --bm25 --k1 0.9 --b 0.4) and set
    --hits to depth 1000 ('rankings computed to depth 1000')."""
    cmd = [
        sys.executable, "-m", "pyserini.search.lucene",
        "--threads", str(threads),
        "--batch-size", str(batch_size),
        "--index", INDEX,
        "--topics", topics_tsv,
        "--output", out_run,
        "--hits", str(DEPTH),
        "--bm25", "--k1", str(K1), "--b", str(B),
    ]
    print(">>> BM25:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_run


# metric name -> (extra flags, trec_eval -m measure, key in output)
_METRICS = {
    "map":        (["-l", "2"], "map",         "map"),
    "ndcg_cut_10": ([],          "ndcg_cut.10", "ndcg_cut_10"),
    "recall_1000": (["-l", "2"], "recall.1000", "recall_1000"),
}


def _trec_eval(measure_flags: list[str], measure: str, run: str) -> str:
    cmd = [
        sys.executable, "-m", "pyserini.eval.trec_eval",
        "-c", *measure_flags, "-m", measure, QRELS, run,
    ]
    print(">>> eval:", " ".join(cmd))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out.stdout


def _parse_metric(trec_out: str, key: str) -> float:
    """trec_eval prints:  <measure>\\tall\\t<value>  — grab the 'all' row."""
    for line in trec_out.splitlines():
        parts = re.split(r"\s+", line.strip())
        if len(parts) == 3 and parts[0] == key and parts[1] == "all":
            return float(parts[2])
    raise ValueError(f"could not parse metric {key!r} from trec_eval output:\n{trec_out}")


def evaluate(run: str) -> dict[str, float]:
    """Return {map, ndcg_cut_10, recall_1000} for a run file, per Appendix A."""
    results: dict[str, float] = {}
    for name, (flags, measure, key) in _METRICS.items():
        out = _trec_eval(flags, measure, run)
        results[name] = _parse_metric(out, key)
    return results


def run_and_evaluate(topics_tsv: str, out_run: str, *, threads: int = 16) -> dict[str, float]:
    """Full pipeline: BM25 search over topics -> trec_eval -> metrics dict."""
    run_bm25(topics_tsv, out_run, threads=threads)
    return evaluate(out_run)


# --- in-process search (for Stage 3 DPO candidate scoring) ------------------
# Scoring thousands of candidate pseudo-docs via the CLI would spawn a JVM per
# call. Instead we load the prebuilt index ONCE with LuceneSearcher and reuse it.
_SEARCHER = None


def get_searcher():
    """Lazily load (and cache) the prebuilt BM25 index with k1=0.9, b=0.4."""
    global _SEARCHER
    if _SEARCHER is None:
        from pyserini.search.lucene import LuceneSearcher
        _SEARCHER = LuceneSearcher.from_prebuilt_index(INDEX)
        _SEARCHER.set_bm25(K1, B)
    return _SEARCHER


def reciprocal_rank(reformulated_query: str, gold_pid: str, *, k: int = 100) -> float:
    """Reciprocal rank of the gold passage for a reformulated query.

    Returns 1/rank if gold_pid appears in the top-k BM25 hits, else 0.0.
    This is the Stage-3 DPO preference signal (retrieval feedback)."""
    searcher = get_searcher()
    hits = searcher.search(reformulated_query, k=k)
    for i, h in enumerate(hits, start=1):
        if h.docid == gold_pid:
            return 1.0 / i
    return 0.0
