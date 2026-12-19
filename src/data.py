#!/usr/bin/env python3
"""src/data.py — build disjoint SFT / DPO / dev query splits (Phase 2).

From the MS MARCO training queries + qrels, produce three mutually disjoint
query sets, each also disjoint from the TREC DL 2019 evaluation queries, keeping
only queries that have at least one judged-relevant passage.

Outputs (under $Q2D_DATA_DIR/<out_dir>, i.e. scratch):
  queries.sft.tsv    qid \\t query_text
  queries.dpo.tsv    qid \\t query_text
  queries.dev.tsv    qid \\t query_text
  qrels.sft.tsv      qid \\t 0 \\t passage_id \\t label     (qrels restricted to SFT qids)
  qrels.dpo.tsv      qid \\t 0 \\t passage_id \\t label     (qrels restricted to DPO qids)
  pairs.sft.tsv      qid \\t query_text \\t passage_id \\t passage_text
                     (one (query, relevant passage) pair per SFT query — the SFT target)
  splits.meta.json   sizes, seed, disjointness assertions, provenance

Usage:
    source scripts/activate_cslab.sh
    python -m src.data --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone


def _require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.stderr.write(
            f"ERROR: {name} not set. Run 'source scripts/activate_cslab.sh' first "
            f"(it resolves scratch paths).\n")
        sys.exit(2)
    return v


def _load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_queries(path: str) -> dict[str, str]:
    """qid -> query_text"""
    out: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def _read_qrels(path: str) -> dict[str, list[tuple[str, str, str]]]:
    """qid -> list of (zero, passage_id, label) rows."""
    out: dict[str, list[tuple[str, str, str]]] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 4:
                qid, zero, pid, label = parts
                out.setdefault(qid, []).append((zero, pid, label))
    return out


def _dl19_qids(eval_dataset: str) -> set[str]:
    """QIDs of the evaluation set, to exclude from all training splits."""
    from pyserini.search import get_topics
    topics = get_topics(eval_dataset)
    return {str(qid) for qid in topics.keys()}


def _write_queries(path: str, qids: list[str], qtext: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for qid in qids:
            f.write(f"{qid}\t{qtext[qid]}\n")


def _write_qrels(path: str, qids: set[str],
                 qrels: dict[str, list[tuple[str, str, str]]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for qid in qids:
            for zero, pid, label in qrels.get(qid, []):
                f.write(f"{qid}\t{zero}\t{pid}\t{label}\n")
                n += 1
    return n


def _write_sft_pairs(path: str, qids: list[str], qtext: dict[str, str],
                     qrels: dict[str, list[tuple[str, str, str]]],
                     collection: dict[str, str]) -> int:
    """One (query, relevant passage) pair per SFT query. Picks the first judged
    passage whose text is present in the collection."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for qid in qids:
            for _zero, pid, _label in qrels.get(qid, []):
                ptext = collection.get(pid)
                if ptext:
                    f.write(f"{qid}\t{qtext[qid]}\t{pid}\t{ptext}\n")
                    n += 1
                    break
    return n


def _read_collection(path: str, needed: set[str]) -> dict[str, str]:
    """Load only the passages we need (SFT targets) to bound memory."""
    out: dict[str, str] = {}
    if not needed:
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            tab = line.find("\t")
            if tab == -1:
                continue
            pid = line[:tab]
            if pid in needed:
                out[pid] = line[tab + 1:].rstrip("\n")
                if len(out) == len(needed):
                    break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = _load_yaml(args.config)
    seed = int(cfg["seed"])
    sizes = cfg["sizes"]
    eval_dataset = cfg["eval_dataset"]
    paths = cfg["paths"]

    data_dir = _require_env("Q2D_DATA_DIR")
    q_path = os.path.join(data_dir, paths["queries"])
    qr_path = os.path.join(data_dir, paths["qrels"])
    coll_path = os.path.join(data_dir, paths["collection"])
    out_dir = os.path.join(data_dir, paths["out_dir"])
    os.makedirs(out_dir, exist_ok=True)

    print(f">>> seed={seed}  sizes={sizes}  eval={eval_dataset}")
    print(f">>> queries={q_path}")
    print(f">>> qrels={qr_path}")

    print(">>> loading queries + qrels ...")
    qtext = _read_queries(q_path)
    qrels = _read_qrels(qr_path)
    print(f"    {len(qtext):,} queries, {len(qrels):,} queries-with-qrels")

    print(">>> loading DL19 eval qids to exclude ...")
    eval_qids = _dl19_qids(eval_dataset)
    print(f"    {len(eval_qids)} eval qids excluded")

    # Eligible = has a query text AND >=1 qrel AND not in eval set.
    eligible = [qid for qid in qrels.keys() if qid in qtext and qid not in eval_qids]
    print(f">>> {len(eligible):,} eligible judged training queries")

    need = sizes["sft"] + sizes["dpo"] + sizes["dev"]
    if need > len(eligible):
        sys.stderr.write(
            f"ERROR: requested {need:,} queries but only {len(eligible):,} eligible. "
            f"Lower sizes in {args.config}.\n")
        return 1

    rng = random.Random(seed)
    rng.shuffle(eligible)

    sft_ids = eligible[:sizes["sft"]]
    dpo_ids = eligible[sizes["sft"]:sizes["sft"] + sizes["dpo"]]
    dev_ids = eligible[sizes["sft"] + sizes["dpo"]:need]

    # --- disjointness assertions (mutual + vs eval) ---
    s_sft, s_dpo, s_dev = set(sft_ids), set(dpo_ids), set(dev_ids)
    assert not (s_sft & s_dpo), "SFT/DPO overlap!"
    assert not (s_sft & s_dev), "SFT/dev overlap!"
    assert not (s_dpo & s_dev), "DPO/dev overlap!"
    assert not (s_sft & eval_qids), "SFT/eval overlap!"
    assert not (s_dpo & eval_qids), "DPO/eval overlap!"
    assert not (s_dev & eval_qids), "dev/eval overlap!"
    print(">>> disjointness OK (SFT/DPO/dev mutually disjoint and disjoint from eval)")

    # --- write splits ---
    _write_queries(os.path.join(out_dir, "queries.sft.tsv"), sft_ids, qtext)
    _write_queries(os.path.join(out_dir, "queries.dpo.tsv"), dpo_ids, qtext)
    _write_queries(os.path.join(out_dir, "queries.dev.tsv"), dev_ids, qtext)
    n_qrels_sft = _write_qrels(os.path.join(out_dir, "qrels.sft.tsv"), s_sft, qrels)
    n_qrels_dpo = _write_qrels(os.path.join(out_dir, "qrels.dpo.tsv"), s_dpo, qrels)

    # SFT pairs need passage text: gather the first relevant pid per SFT query.
    needed_pids = set()
    for qid in sft_ids:
        rows = qrels.get(qid, [])
        if rows:
            needed_pids.add(rows[0][1])
    print(f">>> loading {len(needed_pids):,} SFT target passages from collection ...")
    collection = _read_collection(coll_path, needed_pids)
    n_pairs = _write_sft_pairs(
        os.path.join(out_dir, "pairs.sft.tsv"), sft_ids, qtext, qrels, collection)
    print(f"    wrote {n_pairs:,} SFT (query, passage) pairs")

    # --- metadata ---
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "eval_dataset": eval_dataset,
        "eval_qids_excluded": len(eval_qids),
        "eligible_judged_queries": len(eligible),
        "sizes": {"sft": len(sft_ids), "dpo": len(dpo_ids), "dev": len(dev_ids)},
        "qrels_rows": {"sft": n_qrels_sft, "dpo": n_qrels_dpo},
        "sft_pairs": n_pairs,
        "disjoint": True,
        "sources": {"queries": q_path, "qrels": qr_path, "collection": coll_path},
    }
    with open(os.path.join(out_dir, "splits.meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f">>> done. splits in {out_dir}")
    print(json.dumps(meta["sizes"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
