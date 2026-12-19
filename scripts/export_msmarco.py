#!/usr/bin/env python3
"""export_msmarco.py — export MS MARCO V1 passage data to TSV via ir_datasets.

Microsoft disabled public access to the old msmarco.blob.core.windows.net
endpoint (HTTP 409), so we obtain the corpus through ir_datasets, the maintained
standard source for IR collections. This writes the three files Stages 2-3 need,
in the exact tab-separated layout the assignment specifies:

    collection.tsv      passage_id \\t passage_text        (msmarco-passage)
    queries.train.tsv   qid        \\t query_text          (msmarco-passage/train)
    qrels.train.tsv     qid \\t 0 \\t passage_id \\t label  (msmarco-passage/train/judged)

ir_datasets downloads + caches the raw data under $IR_DATASETS_HOME (pointed at
scratch by scripts/activate_cslab.sh), then we stream it to TSV. Re-running skips
files already fully written (a .done marker guards each).

Usage (normally invoked by scripts/download_data.sh):
    python scripts/export_msmarco.py --out-dir "$Q2D_DATA_DIR/raw"
"""
from __future__ import annotations

import argparse
import os
import sys


def _ensure_cache_off_home(out_dir: str) -> str:
    """Force ir_datasets' cache onto scratch BEFORE it is imported.

    ir_datasets defaults to ~/.ir_datasets, and the MS MARCO tarball (~1.5GB+)
    will blow the home quota. We derive the cache from Q2D_CACHE_ROOT (scratch)
    or, failing that, from the output dir's scratch root, and refuse to run if
    the cache would land under the home directory.
    """
    cache = os.environ.get("IR_DATASETS_HOME")
    if not cache:
        root = os.environ.get("Q2D_CACHE_ROOT")
        if root:
            cache = os.path.join(root, "ir_datasets")
        else:
            # Fall back to a sibling of the (scratch) output dir.
            cache = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "ir_datasets")

    cache = os.path.abspath(os.path.expanduser(cache))
    home = os.path.abspath(os.path.expanduser("~"))
    if cache == home or cache.startswith(home + os.sep):
        sys.stderr.write(
            f"ERROR: ir_datasets cache would land in your HOME ({cache}).\n"
            f"       The MS MARCO corpus is multi-GB and will exceed the home quota.\n"
            f"       Run 'source scripts/activate_cslab.sh' first (sets Q2D_CACHE_ROOT\n"
            f"       on scratch), or export IR_DATASETS_HOME to a scratch path.\n"
        )
        sys.exit(3)

    os.makedirs(cache, exist_ok=True)
    os.environ["IR_DATASETS_HOME"] = cache
    return cache


def _export(ds_id: str, kind: str, out_path: str) -> int:
    """Stream one dataset component to TSV. Returns rows written."""
    import ir_datasets

    done = out_path + ".done"
    if os.path.exists(done):
        print(f"    [skip] {os.path.basename(out_path)} already exported")
        with open(out_path, "rb") as f:
            return sum(1 for _ in f)

    ds = ir_datasets.load(ds_id)
    tmp = out_path + ".tmp"
    n = 0
    print(f"    [export] {ds_id} -> {os.path.basename(out_path)} ({kind}) ...")
    with open(tmp, "w", encoding="utf-8") as f:
        if kind == "docs":
            for d in ds.docs_iter():
                # collapse any stray tabs/newlines in passage text
                text = d.text.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                f.write(f"{d.doc_id}\t{text}\n")
                n += 1
        elif kind == "queries":
            for q in ds.queries_iter():
                text = q.text.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                f.write(f"{q.query_id}\t{text}\n")
                n += 1
        elif kind == "qrels":
            for qr in ds.qrels_iter():
                # TREC qrels format: qid  0  docid  relevance
                f.write(f"{qr.query_id}\t0\t{qr.doc_id}\t{qr.relevance}\n")
                n += 1
        else:
            raise ValueError(f"unknown kind: {kind}")

    os.replace(tmp, out_path)
    with open(done, "w") as f:
        f.write(str(n))
    print(f"    [done ] {os.path.basename(out_path)}: {n:,} rows")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="directory for the TSV files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Must happen BEFORE importing ir_datasets so the cache lands on scratch.
    cache = _ensure_cache_off_home(args.out_dir)

    try:
        import ir_datasets  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: ir_datasets not installed ({e}). "
              f"pip install ir_datasets (it is in requirements.txt).", file=sys.stderr)
        return 2

    print(f">>> ir_datasets cache: {cache}")
    print(f">>> writing TSVs to: {args.out_dir}")

    _export("msmarco-passage", "docs",
            os.path.join(args.out_dir, "collection.tsv"))
    _export("msmarco-passage/train", "queries",
            os.path.join(args.out_dir, "queries.train.tsv"))
    _export("msmarco-passage/train/judged", "qrels",
            os.path.join(args.out_dir, "qrels.train.tsv"))

    print(">>> export complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
