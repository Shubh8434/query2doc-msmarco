# Execution Plan — Lightweight LLM Fine-Tuning for Query Expansion on MS MARCO

**Assignment:** Design, implement, and evaluate a lightweight open-weight LLM for query expansion  
in sparse (BM25) retrieval, following Query2Doc. Compare three configurations: zero-shot, SFT, and  
SFT + DPO (with a retrieval-based preference signal).

**Deadline:** December 25, 2026, 11:59 PM

**Priority (per the brief):** methodological soundness, reproducibility, implementation quality, and  
depth of analysis — *over* absolute retrieval effectiveness.

 *

## Fixed Specifications (do not deviate)

| Item | Specification |
| --- | --- |
| Model | One lightweight open-weight LLM trainable on a laptop GPU (e.g. Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, gemma-3-1b-it). Justify the choice vs. compute budget. |
| Training data | MS MARCO Passage V1 corpus, ~500K training queries, training qrels. |
| Eval data | TREC Deep Learning 2019 (passage task) queries + qrels (`dl19-passage`). |
| Retrieval tooling | Pyserini with prebuilt BM25 index `msmarco-v1-passage`. |
| Prompt (verbatim) | `Write a passage that answers the given query:\nQuery: {query_text}\nPassage:` |
| Generation | Cap at 128 output tokens. Eval generation deterministic/seed-fixed. Stage 3 requires sampling for diverse candidates. |
| Query2Doc construction | `reformulated_query = (original_query × 5) + pseudo_passage` |
| Topics file format | Tab-separated, one query per line: `<qid>\t<reformulated_query>` |
| BM25 params | `--k1 0.9 --b 0.4`, rankings to depth 1000 |
| Metrics | MAP (`-l 2`), nDCG@10 (graded), Recall@1000 (`-l 2`) |

 *

## Phase 0 — Setup & Environment ✅ DONE

> **Compute target: UofT CS SLURM cluster** (`gpunodes` partition; one NVIDIA GPU per node —  
> A6000 49GB / 4090 24GB / A4500 20GB / A4000 16GB / A2000 12GB / 2070-2080 8GB). The local machine  
> is **dev-only** (edit + Git). The lab recommends Python **venv** (not conda); jobs run via  
> `srun`/`sbatch`; max wall time 5 days; GPU billed 16× CPU; large data lives in expiring  
> `/scratch/scratch-space/expires-*`. See `scripts/slurm/README.md`.

1. Repo structure created (src/, scripts/, scripts/slurm/, data/{raw,processed}/, runs/, models/, report/) + .gitignore.
2. Environments: cluster venv via scripts/setup_env_cslab.sh (Python 3.12 + local OpenJDK 21); local conda via scripts/setup_env.sh / environment.yml.
3. Dependencies pinned: requirements.txt (base: pyserini, transformers, peft, trl, datasets, accelerate, bitsandbytes[Linux]); torch installed separately per platform (CUDA wheel on cluster, MPS wheel locally).
4. GPU/env verification: scripts/verify_env.py (Python 3.12, torch + accelerator CUDA/MPS/CPU, HF stack, Java 21, Pyserini). SLURM templates in scripts/slurm/ (train_sft, train_dpo, eval_dl19, interactive_gpu); caches routed to scratch via scripts/scratch.sh + scripts/activate_cslab.sh.
5. Agree to the MS MARCO terms and conditions before downloading data (action required at Phase 1 start).

## Phase 1 — Data Acquisition  ✅ DONE (verified on cluster: all 6 checks passed)

> Data obtained via **ir_datasets** (the old msmarco.blob endpoint now returns HTTP 409). All files +
> the Pyserini BM25 index live on scratch. verify_data.py passed: collection 8.84M, queries ~808K,
> qrels ~532K (labels=1), DL19 43 topics, msmarco-v1-passage index probe OK.

> **Scripted:** `scripts/download_data.sh` (resumable, T&C-gated) downloads into `$Q2D_DATA_DIR/raw`
> on scratch; `scripts/verify_data.py` validates files + Pyserini resources. Run after
> `source scripts/activate_cslab.sh`, with `Q2D_ACCEPT_MSMARCO_TERMS=1`.

6. [x] Download MS MARCO Passage V1 collection (passage_id, passage_text) -> collection.tsv (~8.84M).
7. [x] Download MS MARCO training queries (qid, query_text) -> queries.train.tsv (~808K).
8. [x] Download MS MARCO training qrels (qid, 0, doc_id, label=1) -> qrels.train.tsv (~532K).
9. [x] Confirm Pyserini's prebuilt BM25 index msmarco-v1-passage downloads/loads (probe search in verify_data.py).
10. [x] Load TREC DL 2019 passage topics and qrels via Pyserini (dl19-passage, 43 topics).

> Steps 6-10 are scripted and ready. Mark data **verified** only after `verify_data.py` passes on the node
> (the actual download + index fetch happen there, not on the dev laptop).

## Phase 2 — Data Splitting (critical for validity)  🟡 SCRIPTED (run on cluster)

> **Scripted:** `scripts/build_splits.sh` -> `python -m src.data --config configs/data.yaml`.
> Writes to `$Q2D_DATA_DIR/processed`. Seed 42. Sizes: SFT 100K, DPO 20K, dev 2K (config-driven).

11. [x] Partition judged training queries into disjoint SFT / DPO / dev sets (seeded shuffle; only queries with >=1 qrel are eligible).
12. [x] Exclude any query overlapping the TREC DL 2019 eval set; code asserts mutual + vs-eval disjointness (hard-fails otherwise).
13. [x] Sample-size justification recorded in `configs/data.yaml` (modest subset of ~503K eligible: methodology > scale per the brief; DPO kept small because each query needs multiple sampled candidates + a BM25 run each).

Outputs: `queries.{sft,dpo,dev}.tsv`, `qrels.{sft,dpo}.tsv`, `pairs.sft.tsv` (SFT target =
query→relevant passage), `splits.meta.json`. Run `build_splits.sh` on a GPU node (needs scratch +
Pyserini `get_topics`).

## Phase 3 — Retrieval/Eval Harness (build once, reuse everywhere)  ✅ DONE (code + local tests)

> **Code:** `src/prompt.py` (prompt + reformulation + topics writer) and `src/retrieval.py` (BM25 +
> trec_eval). Unit-tested locally: prompt byte-exact, reformulation x5, TSV-safe, metric parser OK.

14. [x] Verbatim prompt template (`PROMPT_TEMPLATE`, byte-exact to the brief; verified against the PDF).
15. [x] Query2Doc construction `reformulate()` = (original_query × 5) + pseudo_passage (tabs/newlines scrubbed).
16. [x] `write_topics_tsv()` -> `<qid>\t<reformulated_query>`, one single line per query.
17. [x] `run_bm25()` -> `pyserini.search.lucene --index msmarco-v1-passage --bm25 --k1 0.9 --b 0.4 --hits 1000`.
18. [x] `evaluate()` -> three `trec_eval` calls: MAP (`-l 2`), nDCG@10 (graded, no `-l`), Recall@1000 (`-l 2`), qrels `dl19-passage`.
19. [ ] Smoke-test on the cluster against built-in `dl19-passage` topics to confirm a baseline BM25 number *(run after Phase 4 generation, or standalone)*.

## Phase 4 — Stage 1: Zero-Shot Baseline  ✅ DONE (MAP 0.3698 / nDCG@10 0.5671 / R@1000 0.8384)

> **Code:** `src/generate.py` + `src/run_eval.py`, config `configs/zeroshot.yaml`
> (Qwen2.5-1.5B-Instruct, greedy, 128 tokens). Submit: `sbatch scripts/slurm/eval_dl19.sbatch
> --model-config configs/zeroshot.yaml`, or run `python -m src.run_eval --model-config configs/zeroshot.yaml`.

20. [x] Load the chosen base model (Qwen2.5-1.5B-Instruct; justified in `configs/zeroshot.yaml`).
21. [x] Generate one pseudo-document per DL 2019 query (128-token cap, deterministic greedy decoding).
22. [x] Decoding justified: greedy `do_sample=false` (deterministic → reproducible); temperature/top-p inactive at eval (documented in `configs/zeroshot.yaml`).
23. [x] Build reformulated topics TSV → BM25 → trec_eval, wired in `src/run_eval.py`.
24. [x] Stage 1 results recorded: MAP 0.3698, nDCG@10 0.5671, Recall@1000 0.8384 (Qwen2.5-1.5B-Instruct, greedy, on A6000).

## Phase 5 — Stage 2: Supervised Fine-Tuning (SFT)  ✅ DONE (MAP 0.3822 / nDCG@10 0.5710 / R@1000 0.8512)

> **Code:** `src/train_sft.py` (LoRA via peft + trl SFTTrainer), `configs/sft.yaml` (hparams),
> `configs/eval_sft.yaml` (checkpoint eval). Train: `sbatch scripts/slurm/train_sft.sbatch`
> (or `python -m src.train_sft --config configs/sft.yaml`). Eval: `python -m src.run_eval
> --model-config configs/eval_sft.yaml`.

25. [x] SFT data = `pairs.sft.tsv` (query → judged-relevant passage) from Phase 2.
26. [x] Training input wrapped in the SAME verbatim prompt (chat template) as inference; loss on completion only.
27. [x] LoRA fine-tune (r=16, α=32) on the 100K SFT pairs.
28. [x] Hyperparameters + sample size justified in `configs/sft.yaml` (lr 2e-4, 1 epoch, eff. batch 32, LoRA on attn+MLP).
29. [x] Save LoRA adapter + tokenizer to `$Q2D_CACHE_ROOT/models/sft`.
30. [x] Re-use the identical eval pipeline via `configs/eval_sft.yaml` (run_eval loads base + merges adapter).
31. [x] Stage 2 results recorded: MAP 0.3822, nDCG@10 0.5710, Recall@1000 0.8512 (improves on zero-shot across all three).

## Phase 6 — Stage 3: DPO with Retrieval Feedback  ✅ DONE (2313 pairs: MAP 0.3807 / nDCG@10 0.5773 / R@1000 0.8390 — best nDCG@10)

> **Code:** `src/build_dpo_pairs.py` (preference pairs) + `src/train_dpo.py` (DPOTrainer),
> `configs/dpo.yaml`, `configs/eval_dpo.yaml`. Run: `sbatch scripts/slurm/train_dpo.sbatch` (builds
> pairs then trains), eval `python -m src.run_eval --model-config configs/eval_dpo.yaml`.

32. [x] Start from the SFT checkpoint (merged), use the disjoint DPO query split.
33. [x] Sample N=6 candidate pseudo-docs per query (sampling, temp 0.9 / top-p 0.95).
34. [x] BM25 retrieval per candidate via in-process LuceneSearcher (index loaded once).
35. [x] Score each candidate by rank of the gold passage (top-100 search).
36. [x] **Preference criterion (stated):** reciprocal rank of the gold passage; chosen = highest RR, rejected = lowest RR.
37. [x] **Degenerate handling (stated):** if all candidates tie on RR (incl. all-fail at 0 or all-equal), there is no signal → SKIP the query; else best-vs-worst.
38. [x] Form pairs (chosen = stronger retrieval, rejected = weaker) → `pairs.dpo.jsonl`.
39. [x] Train with TRL `DPOTrainer` (β=0.1, lr 5e-6, 1 epoch; LoRA on top of merged SFT).
40. [x] Save merged DPO model to `$Q2D_CACHE_ROOT/models/dpo`.
41. [x] Re-use the identical deterministic eval pipeline via `configs/eval_dpo.yaml`.
42. [x] Stage 3 results recorded (2313 preference pairs from 3000 queries): MAP 0.3807, nDCG@10 0.5773 (best of all three), Recall@1000 0.8390. DPO sharpens top-10 ranking at a slight cost to deep recall.

## Phase 7 — Results & Analysis  ✅ DONE

43. [x] Comparison table assembled (README, PLAN, technical report).
44. [x] Differences discussed in `report/technical_report.md` §9 (zero-shot expansion, SFT passage-style, DPO top-rank sharpening; nDCG@10 best under DPO, MAP/Recall best under SFT).
45. [x] Limitations + future work in report §10–11 (DPO preference budget, single seed, 43-query DL19, reciprocal-rank signal, env drift).

## Phase 8 — Deliverables  ✅ DONE

46. [x] End-to-end reproduction instructions in `README.md` (download → splits → train → eval; SLURM templates).
47. [x] Technical report `report/technical_report.md` (methodology, model selection, implementation, hyperparameters, sample-size justification, setup, results, analysis, limitations, future work).
48. [x] Pushed to public GitHub repo (github.com/Shubh8434/query2doc-msmarco). Clean-clone checklist + `scripts/smoke_test.sh` (tiny end-to-end run) added for reproduction verification.
49. [ ] Prepare for interview — be able to explain every component + findings (your task).

 *

## Reference Commands (Appendix A)

**BM25 run:**

```bash
python -m pyserini.search.lucene \
  --threads 16 --batch-size 128 \
  --index msmarco-v1-passage \
  --topics reformulated_queries.tsv \
  --output run.msmarco-v1-passage.bm25-default.dl19.txt \
  --bm25 --k1 0.9 --b 0.4
```

**Evaluation:**

```bash
python -m pyserini.eval.trec_eval -c -l 2 -m map dl19-passage \
  run.msmarco-v1-passage.bm25-default.dl19.txt

python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 dl19-passage \
  run.msmarco-v1-passage.bm25-default.dl19.txt

python -m pyserini.eval.trec_eval -c -l 2 -m recall.1000 dl19-passage \
  run.msmarco-v1-passage.bm25-default.dl19.txt
```

 *

## Results Table (to fill in)

| Configuration | MAP | nDCG@10 | Recall@1000 |
| --- | --- | --- | --- |
| Zero-shot | 0.3698 | 0.5671 | 0.8384 |
| SFT | 0.3822 | 0.5710 | 0.8512 |
| SFT + DPO | 0.3807 | 0.5773 | 0.8390 |

 *

## Open Decisions (to justify in the report)

- [ ] Model choice (0.5B vs 1.5B vs gemma-3-1b) vs. cluster GPU VRAM (target A4500 20GB / 4090 24GB; A6000 49GB for headroom).
- [ ] SFT training sample size.
- [ ] DPO query-set size and number of candidates sampled per query.
- [ ] Eval decoding params (temperature, top-p) — deterministic/seed-fixed.
- [ ] Stage 3 sampling decoding params (for diversity).
- [ ] DPO preference criterion (rank vs. reciprocal rank vs. Top-10 hit).
- [ ] Degenerate-case handling (all/none candidates succeed).