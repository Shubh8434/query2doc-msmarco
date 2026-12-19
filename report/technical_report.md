# Lightweight LLM Fine-Tuning for Query Expansion on MS MARCO

**Technical Report**

Query expansion for sparse (BM25) retrieval with a lightweight open-weight LLM, following
[Query2Doc](https://arxiv.org/abs/2303.07678). We compare three configurations on TREC Deep Learning
2019 (passage task): zero-shot generation, supervised fine-tuning (SFT), and SFT followed by Direct
Preference Optimization (DPO) with a retrieval-based preference signal.

Code and full reproduction instructions: `README.md`. Pipeline plan: `PLAN.md`.

---

## 1. Overview and objectives

An LLM generates a pseudo-document that answers a query; following Query2Doc, the pseudo-document is
concatenated with the original query (repeated five times to up-weight its terms) to form an expanded
query that is retrieved with BM25. We measure whether, and how, fine-tuning the generator improves
sparse retrieval, prioritising methodological soundness and reproducibility over absolute scores.

## 2. Model selection

**Chosen model: `Qwen/Qwen2.5-1.5B-Instruct`.** The brief suggested Qwen2.5-0.5B/1.5B-Instruct or
gemma-3-1b-it. We chose the 1.5B Qwen because:

- On the available cluster GPUs (24 GB RTX 4090 and 49 GB RTX A6000) it trains and generates
  comfortably with LoRA, well within budget.
- It produces noticeably more coherent pseudo-documents than the 0.5B variant; pseudo-document quality
  directly drives the quality of BM25 expansion terms.
- It is an instruction-tuned model with a chat template, so the verbatim prompt can be wrapped
  consistently at both training and inference time.

The choice is config-driven (`configs/*.yaml`); switching to 0.5B or gemma is a one-line change.

## 3. Data

- **Corpus / training signal:** MS MARCO Passage V1 — collection (8,841,823 passages), training queries
  (~809K), and training qrels (~532K judgments). Obtained via **`ir_datasets`** (`msmarco-passage`,
  `/train`, `/train/judged`), because Microsoft disabled anonymous access to the historical
  `msmarco.blob.core.windows.net` endpoint (HTTP 409). `ir_datasets` is the maintained standard source
  and improves reproducibility.
- **Evaluation:** TREC DL 2019 passage task (`dl19-passage`, 43 judged queries), loaded through Pyserini.
- **Retrieval index:** Pyserini prebuilt BM25 index `msmarco-v1-passage`.

## 4. Query splits, disjointness, and sample-size justification

From the judged training queries we build three **mutually disjoint** sets, each also disjoint from the
DL 2019 evaluation queries (enforced by assertions in `src/data.py`, which hard-fail on any overlap).
Only queries with at least one judged-relevant passage are eligible, so every SFT example has a target
and every DPO query has a gold passage to score retrieval against. Splits are deterministic (seed 42).

| Split | Size | Role |
|-------|------|------|
| SFT | 100,000 queries | supervised fine-tuning (query → relevant passage) |
| DPO | 3,000 queries (→ 2,313 usable preference pairs) | retrieval-feedback preference optimization |
| dev | 2,000 queries | held-out sanity set |

**Sample-size justification.** The brief leaves the training size to us and rewards justification over
scale. We draw a modest subset of the ~503K eligible judged queries:
- **SFT 100K** — enough to shift generation toward passage-style text in a single epoch without
  excessive training time on one GPU.
- **DPO 3,000 queries** — DPO is the expensive stage (per query: multiple sampled generations plus a
  BM25 retrieval per candidate). 3,000 queries yield 2,313 preference pairs after degenerate cases are
  removed; this is a deliberate compute trade-off. An earlier 1,000-query run (729 pairs) under-fit the
  preference signal; scaling to 3,000 produced the improvement reported below, which is itself an
  informative data-size observation.

## 5. Method

### 5.1 Prompt and Query2Doc reformulation

The verbatim prompt (brief §3), used identically at training and inference:

```
Write a passage that answers the given query:
Query: {query_text}
Passage:
```

Reformulation (brief §4 / Appendix A): `reformulated_query = (original_query × 5) + pseudo_passage`.
The 5× repetition up-weights the original query terms under BM25; the pseudo-document contributes
expansion terms. Reformulated queries are written to a tab-separated topics file
(`<qid>\t<reformulated_query>`). Implemented in `src/prompt.py` (prompt is byte-exact to the brief).

### 5.2 Stage 1 — Zero-shot

The base model generates one pseudo-document per DL 2019 query with **greedy, deterministic** decoding
(`do_sample=False`), capped at 128 new tokens (brief §3). Greedy decoding is the most reproducible
choice, so temperature/top-p are inactive at eval; decoding is seed-fixed (seed 42).

### 5.3 Stage 2 — Supervised fine-tuning (SFT)

LoRA fine-tuning (`peft` + TRL `SFTTrainer`) on the SFT pairs. The training input is the **same
chat-template prompt used at inference**, and the target is the judged-relevant passage; loss is
computed **only on the completion** (`completion_only_loss=True`), so the model learns to produce
passage-style text rather than echo the prompt. LoRA (rather than full fine-tuning) is the
lightweight-budget choice and trains in minutes.

### 5.4 Stage 3 — DPO with retrieval feedback

Starting from the merged SFT model, for each DPO query we sample N=6 candidate pseudo-documents
(temperature 0.9, top-p 0.95 — Stage 3 requires sampling for diversity), reformulate each, and run BM25
using an in-process `LuceneSearcher` (index loaded once, not a subprocess per candidate).

**Preference criterion (explicit).** A candidate's score is the **reciprocal rank** of the gold passage
in the top-100 BM25 hits (0 if absent). The candidate with the highest reciprocal rank is the **chosen**
response; the lowest is **rejected** — i.e. the generation that retrieves the gold passage nearer the
top is preferred.

**Degenerate-case handling (explicit).** If all N candidates tie on reciprocal rank — including when
none retrieve the gold passage (all 0) or all retrieve it equally — there is no usable preference
signal, so the query is **skipped**. Otherwise the pair is best-vs-worst. On the 3,000 DPO queries, 687
(~23%) were skipped as degenerate and 2,313 usable pairs were kept. Training uses TRL `DPOTrainer`
(β=0.1), a fresh LoRA adapter on top of the merged SFT model, and the result is merged and saved as a
standalone model.

## 6. Evaluation protocol

All three configurations are scored with the identical pipeline (`src/run_eval.py` + `src/retrieval.py`)
using the exact reference commands from Appendix A: BM25 with `--k1 0.9 --b 0.4` to depth 1000, then
`trec_eval` for MAP (`-l 2`), nDCG@10 (graded), and Recall@1000 (`-l 2`) against the `dl19-passage`
qrels. MAP and Recall binarize graded judgments at relevance grade ≥ 2; nDCG@10 uses the graded
judgments directly.

## 7. Experimental setup

- **Compute:** University of Toronto CS Department SLURM cluster, `gpunodes` partition (one GPU per
  node). Runs used RTX 4090 (24 GB) and RTX A6000 (49 GB).
- **Software:** Python 3.12-target code run on the cluster's Python 3.14 (all dependencies import and
  the GPU is functional; the version check warns rather than fails). PyTorch 2.11 (CUDA 12.8 wheel),
  Transformers 5.27, TRL 1.20, PEFT 0.22, Pyserini ≥1.2 with OpenJDK 21 (Anserini/Lucene requirement).
- **Storage:** all data, caches, model weights, and the venv live on networked scratch (the home quota
  is too small for the ML stack).
- **Determinism:** seed 42 throughout; greedy decoding at evaluation time.

### Hyperparameters

| | SFT | DPO |
|---|---|---|
| Method | LoRA | LoRA on merged SFT |
| LoRA r / α / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 |
| Target modules | q,k,v,o,gate,up,down proj | same |
| Learning rate | 2.5e-4 | 5e-6 |
| Epochs | 1 | 1 |
| Effective batch | 64 | 64 |
| Max seq len | 512 | 640 (prompt ≤128) |
| Scheduler | cosine | cosine |
| DPO β | — | 0.1 |
| Decoding (eval) | greedy, 128 tokens | greedy, 128 tokens |
| Sampling (DPO candidates) | — | temp 0.9, top-p 0.95, N=6 |

## 8. Results

TREC DL 2019 (passage), depth 1000.

| Configuration | MAP | nDCG@10 | Recall@1000 |
|---------------|--------|---------|-------------|
| Zero-shot     | 0.3698 | 0.5671  | 0.8384      |
| SFT           | **0.3822** | 0.5710 | **0.8512** |
| SFT + DPO     | 0.3807 | **0.5773** | 0.8390  |

## 9. Analysis

**Zero-shot Query2Doc already helps.** All three metrics exceed typical plain-BM25 DL19 numbers
(≈0.50 nDCG@10), confirming that appending an LLM-generated pseudo-document — with the original query
up-weighted 5× — adds useful expansion terms without any training.

**SFT improves every metric over zero-shot.** Teaching the model to map a query to a real relevant
passage makes its pseudo-documents more passage-like, surfacing more relevant documents across the full
ranking. The largest gains are in MAP (+0.0124) and Recall@1000 (+0.0128), with a smaller nDCG@10 gain
(+0.0039) since the top-10 was already reasonable. SFT is the best configuration for overall precision
(MAP) and breadth (Recall@1000).

**DPO sharpens the top of the ranking.** With a retrieval-based preference signal optimizing exactly
where the gold passage lands, DPO achieves the **best nDCG@10 of all three (0.5773)** — the metric most
aligned with its objective. It does so at a small cost to deep recall (Recall@1000 0.8390, below SFT)
and is effectively tied with SFT on MAP (0.3807 vs 0.3822). This is a coherent trade-off: DPO pulls
relevant passages toward the top (helping nDCG@10) rather than widening the candidate net (which
Recall@1000 rewards).

**On the strength of the DPO signal.** Training logs show DPO loss hovering near 0.69 with small reward
margins — the reciprocal-rank-from-BM25 preference signal is sparse and noisy, so DPO nudges rather than
transforms the policy. Preference-data scale mattered: an earlier 729-pair run slightly *regressed*
nDCG@10, whereas 2,313 pairs produced the best-in-table nDCG@10. This supports the view that
retrieval-feedback DPO needs sufficient preference data to help.

## 10. Limitations

- **DPO preference budget.** 2,313 pairs over one epoch is modest; the weak reward margins suggest more
  pairs and/or more epochs could strengthen the effect. This was a deliberate compute trade-off.
- **Single run, no variance estimate.** Metrics are from one seed; we do not report confidence
  intervals. DL19 has only 43 queries, so small metric differences should be read cautiously.
- **One gold passage per query** is used for SFT targets and DPO scoring (the first judged relevant
  passage), ignoring additional judgments.
- **Reciprocal-rank signal** depends on the gold passage appearing in the top-100; deeper misses are
  all scored 0, discarding finer gradations.
- **Environment drift.** The cluster ran Python 3.14 and very recent library versions rather than
  Pyserini's tested Python 3.12; all dependencies imported and ran, but this is off the tested config.

## 11. Future work

- Scale DPO preference data (more queries, more candidates) and tune β / epochs; measure the data-size
  vs. nDCG@10 relationship directly.
- Use all judged passages per query, and a graded or rank-margin preference signal rather than a single
  reciprocal rank.
- Report multiple seeds and significance tests given the small DL19 query set.
- Try the 0.5B model and gemma-3-1b-it for a compute-vs-quality comparison, and QLoRA for smaller GPUs.
- Evaluate on additional benchmarks (e.g. TREC DL 2020) to test generalization.

## 12. Reproduction

See `README.md` for environment setup (`scripts/setup_env_cslab.sh`, `scripts/activate_cslab.sh`), data
acquisition (`scripts/download_data.sh`, `scripts/verify_data.py`), split construction
(`scripts/build_splits.sh`), and the per-stage commands. SLURM job templates are in `scripts/slurm/`.
All configs and seeds are committed, so each stage is reproducible end-to-end.
