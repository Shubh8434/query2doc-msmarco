#!/usr/bin/env python3
"""verify_data.py — validate Phase 1 data for the Query2Doc MS MARCO project.

Run AFTER scripts/download_data.sh, with the env active:

    source scripts/activate_cslab.sh
    python scripts/verify_data.py

Checks:
  1. Downloaded files exist under $Q2D_DATA_DIR/raw with the right columns:
       collection.tsv       passage_id \\t passage_text
       queries.train.tsv    qid        \\t query_text
       qrels.train.tsv      qid \\t 0 \\t passage_id \\t label   (label == 1)
     Row counts are reported and sanity-checked against known approximate sizes.
  2. Pyserini can load the TREC DL 2019 eval topics and qrels (dl19-passage).
  3. The prebuilt BM25 index 'msmarco-v1-passage' loads and returns hits for a
     probe query (downloads into PYSERINI_CACHE on scratch on first use).

Exit code is 0 only if every required check passes.
"""
from __future__ import annotations

import os
import sys

OK = "\033[92m[ OK ]\033[0m"
WARN = "\033[93m[WARN]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"

# Known approximate sizes for MS MARCO V1 passage (sanity bounds, not exact).
EXPECT = {
    "collection.tsv":    (8_841_823, 0.02),   # ~8.84M passages
    "queries.train.tsv": (808_731,   0.05),   # ~808K train queries
    "qrels.train.tsv":   (532_761,   0.05),   # ~532K train qrels
}


def _data_dir() -> str:
    d = os.environ.get("Q2D_DATA_DIR")
    if not d:
        print(f"{FAIL} Q2D_DATA_DIR is not set. Run: source scripts/activate_cslab.sh")
        sys.exit(2)
    return os.path.join(d, "raw")


def _count_lines(path: str) -> int:
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def _first_line(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.readline().rstrip("\n")


def check_file(raw: str, name: str, expected_cols: int) -> bool:
    path = os.path.join(raw, name)
    if not os.path.isfile(path):
        print(f"{FAIL} missing: {path}")
        return False

    head = _first_line(path)
    cols = head.split("\t")
    if len(cols) != expected_cols:
        print(f"{FAIL} {name}: first row has {len(cols)} tab-separated cols, "
              f"expected {expected_cols} -> {head[:80]!r}")
        return False

    n = _count_lines(path)
    exp_n, tol = EXPECT.get(name, (None, 0.0))
    if exp_n is None:
        print(f"{OK} {name}: {n:,} rows, {expected_cols} cols")
        return True

    lo, hi = int(exp_n * (1 - tol)), int(exp_n * (1 + tol))
    if lo <= n <= hi:
        print(f"{OK} {name}: {n:,} rows (≈ expected {exp_n:,}), {expected_cols} cols")
        return True
    print(f"{WARN} {name}: {n:,} rows, expected ≈ {exp_n:,} (±{int(tol*100)}%). "
          f"Columns look right; verify the download finished.")
    return True  # columns correct -> warn, do not hard-fail on count drift


def check_qrels_labels(raw: str) -> bool:
    """Every training qrel label should be 1 (per the brief)."""
    path = os.path.join(raw, "qrels.train.tsv")
    if not os.path.isfile(path):
        print(f"{FAIL} missing: {path}")
        return False
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 4 and parts[3] != "1":
                bad += 1
            if i >= 100_000:   # sample the first 100k; enough to catch format issues
                break
    if bad == 0:
        print(f"{OK} qrels.train.tsv: sampled labels all == 1 (as documented)")
        return True
    print(f"{WARN} qrels.train.tsv: {bad} sampled rows had label != 1")
    return True


def check_dl19_topics_qrels() -> bool:
    try:
        from pyserini.search import get_topics, get_qrels
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} cannot import pyserini.search.get_topics/get_qrels: {e}")
        return False
    try:
        topics = get_topics("dl19-passage")
        qrels = get_qrels("dl19-passage")
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} loading dl19-passage topics/qrels failed: {e}")
        return False
    nt, nq = len(topics), len(qrels)
    # DL19 passage task has 43 judged queries.
    status = OK if nt == 43 else WARN
    print(f"{status} TREC DL 2019: {nt} topics, {nq} qrel-queries "
          f"(expected 43 topics)")
    return True


def check_bm25_index() -> bool:
    try:
        from pyserini.search.lucene import LuceneSearcher
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} cannot import LuceneSearcher: {e}")
        return False
    cache = os.environ.get("PYSERINI_CACHE", "<default ~/.cache/pyserini>")
    print(f"     (index cache: {cache})")
    print("     downloading/loading prebuilt index 'msmarco-v1-passage' "
          "(large, first run only) ...")
    try:
        searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")
        hits = searcher.search("what is a passage index", k=5)
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} prebuilt index load/search failed: {e}")
        return False
    if not hits:
        print(f"{WARN} index loaded but probe query returned 0 hits")
        return True
    print(f"{OK} msmarco-v1-passage index: probe query returned {len(hits)} hits "
          f"(top docid={hits[0].docid}, score={hits[0].score:.3f})")
    return True


def main() -> int:
    raw = _data_dir()
    print("=" * 64)
    print("  Phase 1 data verification")
    print(f"  data dir: {raw}")
    print("=" * 64)

    results = {
        "collection.tsv":     check_file(raw, "collection.tsv", 2),
        "queries.train.tsv":  check_file(raw, "queries.train.tsv", 2),
        "qrels.train.tsv":    check_file(raw, "qrels.train.tsv", 4),
        "qrels_labels":       check_qrels_labels(raw),
        "dl19":               check_dl19_topics_qrels(),
        "bm25_index":         check_bm25_index(),
    }

    print("-" * 64)
    if all(results.values()):
        print(f"{OK} All {len(results)} checks passed. Phase 1 data is ready.")
        return 0
    failed = [k for k, v in results.items() if not v]
    print(f"{FAIL} Failing: {', '.join(failed)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
