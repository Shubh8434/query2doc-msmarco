# Lightweight LLM Fine-Tuning for Query Expansion on MS MARCO

Query expansion for sparse (BM25) retrieval with a lightweight open-weight LLM, following
[Query2Doc](https://arxiv.org/abs/2303.07678). An LLM generates a pseudo-document that answers a
query; the pseudo-document is appended to the (up-weighted) original query and retrieved with BM25.

The project compares three configurations on **TREC DL 2019**:

1. **Zero-shot** — base model, no fine-tuning.
2. **SFT** — supervised fine-tuning (query → judged-relevant passage).
3. **SFT + DPO** — Direct Preference Optimization with a retrieval-based preference signal.

See [`PLAN.md`](PLAN.md) for the full line-by-line execution plan.

**New here?** Start with the visual walkthrough and study guide in [`docs/`](docs/), read the full
write-up in [`report/technical_report.md`](report/technical_report.md), and find the raw evaluation
numbers for all three configurations in [`results/`](results/).

---

## Repository layout

```
.
├── src/                      # package: prompt, retrieval, generation, data, training (per phase)
├── scripts/
│   ├── setup_env_cslab.sh    # CS cluster: venv + CUDA torch + pyserini + local JDK21
│   ├── activate_cslab.sh     # source in every cluster job (venv + Java 21 + scratch caches)
│   ├── scratch.sh            # resolve /scratch expiry dir, export HF/Pyserini cache paths
│   ├── setup_env.sh          # local dev: conda env (Apple Silicon / generic)
│   ├── verify_env.py         # checks Python 3.12, torch+GPU, HF stack, Java 21, Pyserini
│   └── slurm/                # sbatch templates (train_sft, train_dpo, eval_dl19) + interactive
├── data/
│   ├── raw/                  # downloaded MS MARCO files (git-ignored; staged to scratch on cluster)
│   └── processed/            # SFT/DPO splits, reformulated topics (git-ignored)
├── runs/                     # BM25 run files + SLURM logs (git-ignored)
├── models/                   # SFT / DPO checkpoints (git-ignored)
├── report/                   # technical report
├── results/                  # committed metrics.json for all three configs (evaluation evidence)
├── docs/                     # visual pipeline walkthrough + interview study guide (PDF)
├── requirements.txt          # base deps (torch installed separately per platform)
├── environment.yml           # local conda env
└── PLAN.md
```

---

## Requirements

- **Python 3.12** and **Java 21** (both required by Pyserini/Anserini).
- An NVIDIA GPU for fine-tuning. Training and evaluation run on the **UofT CS SLURM cluster**
  (`gpunodes` partition). The local machine is used only to edit code and push to Git.

> **Note on compute budget.** Full MS MARCO has ~500K training queries. On a single mid-range cluster
> GPU, both SFT and DPO use a justified *subset* of queries (the brief lets you choose the sample
> size). Rationale and exact counts are documented in the report.

---

## Running on the UofT CS SLURM cluster (primary target)

Training and evaluation are designed for the department's SLURM cluster. See
[`scripts/slurm/README.md`](scripts/slurm/README.md) for the GPU/VRAM table and job templates, and the
[CSLab SLURM docs](https://support.cs.toronto.edu/systems/slurmresource.html).

**Key facts the scripts are built around:**
- Submit jobs from a login host (`comps0.cs` … `comps3.cs`) to the **`gpunodes`** partition; each GPU
  node has a **single GPU**.
- Pick a GPU by VRAM with `--constraint`: `RTX_A6000` (49GB), `RTX_4090` (24GB), `RTX_A4500` (20GB,
  often idle), `RTX_A4000` (16GB), `RTX_A2000` (12GB), `RTX_2080`/`RTX_2070` (8GB).
- Defaults with a GPU are tiny (1 core / 1 GB / 12 h). Always request cores, RAM, and time; **max wall
  time is 5 days**. GPU time is billed at 16× CPU, so free it promptly.
- The CS lab recommends **Python venvs** (not conda), so the cluster setup uses `python -m venv`.
- Large data (MS MARCO corpus, BM25 index, model weights) goes to **expiring scratch space**
  (`/scratch/scratch-space/expires-*`), never your quota-limited home.

### One-time setup (on a GPU node)

```bash
# from a comps login host, grab an interactive GPU shell:
bash scripts/slurm/interactive_gpu.sh            # defaults: RTX_A4500, 4 cores, 32G, 2h

# inside the interactive shell, at the project root:
bash scripts/setup_env_cslab.sh                  # venv + CUDA torch + pyserini + local JDK21
source scripts/activate_cslab.sh                 # venv + JAVA_HOME + scratch caches
python scripts/verify_env.py                     # expect all green
```

`setup_env_cslab.sh` auto-detects the CUDA version from `nvidia-smi` and installs the matching PyTorch
wheel, then provisions a local OpenJDK 21 if the node lacks Java 21. `verify_env.py` reports the
Python/PyTorch versions and accelerator, and confirms Pyserini imports with Java 21 reachable.

### Submitting training / evaluation jobs

```bash
sbatch scripts/slurm/train_sft.sbatch                         # Stage 2 (SFT)
sbatch --constraint=RTX_4090 scripts/slurm/train_dpo.sbatch   # Stage 3 (DPO)
sbatch scripts/slurm/eval_dl19.sbatch --model-config configs/zeroshot.yaml
```

Every job sources `scripts/activate_cslab.sh`, so the venv, Java 21, and scratch caches are set up
automatically. Logs land in `runs/slurm-<jobname>-<jobid>.{out,err}`.

> **Do not** use `--get-user-env` or `--export=ALL,VAR=VALUE` in sbatch on this cluster — both break
> job startup. The templates deliberately avoid them.

---

## Local development (optional, no GPU training)

For editing and quick CPU-only checks on a laptop (the repo was bootstrapped on Apple Silicon), a
conda env is provided. **Fine-tuning is not expected to run here** — use the cluster.

```bash
bash scripts/setup_env.sh        # conda env 'query2doc' (python 3.12 + openjdk 21 + faiss)
conda activate query2doc
python scripts/verify_env.py     # reports MPS/CUDA/CPU accelerator
```

`verify_env.py` is platform-agnostic: it reports whichever accelerator is present (CUDA on the
cluster, MPS on Apple Silicon, else CPU) and verifies Pyserini + Java 21.

---

## Data — MS MARCO (terms & conditions)

**You must agree to the MS MARCO terms and conditions before downloading the data.** The MS MARCO
Passage collection is released under its own license; review and accept it on the official MS MARCO
site before running any download step.

Files used for fine-tuning (Stages 2 and 3), tab-separated:

| File       | Fields (in order)                 |
|------------|-----------------------------------|
| Collection | `passage_id`, `passage_text`      |
| Queries    | `qid`, `query_text`               |
| Qrels      | `qid`, `0`, `doc_id`, `label`     |

In the qrels, column 2 (`0`) is the unused TREC iteration field, `doc_id` is the `passage_id` from the
collection, and every `label` is `1` (that passage is judged relevant for the `qid`). Evaluation uses
**TREC DL 2019** passage topics and qrels (`dl19-passage`), loaded through Pyserini.

### Phase 1 — download & verify

Run on a node with internet (a `gpunode` or a `comps` host), with the environment active so data
lands on **scratch** (`$Q2D_DATA_DIR`), not your home quota:

```bash
source scripts/activate_cslab.sh

# download MS MARCO V1 (collection + train queries + train qrels) -> $Q2D_DATA_DIR/raw
# the T&C gate requires explicit acknowledgement:
Q2D_ACCEPT_MSMARCO_TERMS=1 bash scripts/download_data.sh

# verify files + Pyserini resources (also triggers the prebuilt index download)
python scripts/verify_data.py
```

- `download_data.sh` is **resumable** (`curl -C -` with `.done` markers) and extracts
  `collection.tsv`, `queries.train.tsv`, and `qrels.train.tsv`. It refuses to run unless
  `Q2D_ACCEPT_MSMARCO_TERMS=1` is set.
- The **TREC DL 2019** eval topics/qrels (`dl19-passage`) and the prebuilt BM25 index
  (`msmarco-v1-passage`) are **not** downloaded by the script — Pyserini fetches them automatically
  on first use, into `PYSERINI_CACHE` on scratch. `verify_data.py` forces that fetch and runs a probe
  query so the index is cached before any job needs it.
- `verify_data.py` checks column formats (hard requirement) and row counts (≈ 8.84M passages, ≈ 808K
  train queries, ≈ 532K train qrels; 43 DL19 topics), and confirms every sampled train qrel label is 1.

> **Scratch expiry.** The BM25 index is multi-GB and lives on scratch, which rotates (~15 days). If
> your scratch dir lapses, re-run `verify_data.py` to re-fetch, or re-stage onto a newer dir.

---

## Phase 2 — query splits

Build three **mutually disjoint** query sets (all disjoint from the TREC DL 2019 eval queries) from
the judged training queries. Run on a GPU node (scratch + Pyserini `get_topics` are needed):

```bash
source scripts/activate_cslab.sh
bash scripts/build_splits.sh                 # uses configs/data.yaml (seed 42)
```

Outputs under `$Q2D_DATA_DIR/processed` (scratch):

| File | Contents |
|------|----------|
| `queries.sft.tsv` | SFT queries (`qid \t query_text`) |
| `queries.dpo.tsv` | DPO queries — disjoint from SFT |
| `queries.dev.tsv` | small held-out dev set |
| `qrels.{sft,dpo}.tsv` | qrels restricted to each split |
| `pairs.sft.tsv` | SFT target: `qid \t query \t passage_id \t passage_text` |
| `splits.meta.json` | sizes, seed, disjointness + provenance |

**Eligibility & disjointness.** Only queries with at least one judged-relevant passage are used (so
every SFT example has a target and every DPO query has a gold passage to score retrieval against).
The builder asserts SFT/DPO/dev are mutually disjoint and none overlaps the eval set — it hard-fails
rather than leak.

**Sample sizes (justified in `configs/data.yaml`).** Defaults: **SFT 100K, DPO 20K, dev 2K**, drawn
from ~503K eligible judged queries. The brief rewards methodology over absolute scores and lets us
choose the size; DPO is kept smaller because each DPO query requires sampling multiple candidates and
running a BM25 retrieval per candidate (the expensive step). All sizes are config-driven — scaling up
is a one-line edit.

---

## Phase 3 — retrieval / evaluation harness

The shared backbone reused by all three configurations, implementing the brief exactly.

**`src/prompt.py`**
- `PROMPT_TEMPLATE` — the verbatim prompt from section 3 (byte-for-byte):
  `Write a passage that answers the given query:\nQuery: {query_text}\nPassage:`
- `reformulate(query, pseudo_doc)` — Query2Doc expansion `(query × 5) + pseudo_passage`; the 5×
  repetition up-weights the original query terms under BM25.
- `write_topics_tsv()` — emits `<qid>\t<reformulated_query>`, one single line per query (tabs/newlines
  in text are scrubbed so the 2-column format can't break).

**`src/retrieval.py`**
- `run_bm25()` — `pyserini.search.lucene --index msmarco-v1-passage --bm25 --k1 0.9 --b 0.4
  --hits 1000` (depth 1000, exactly Appendix A).
- `evaluate()` — three `trec_eval` calls against the `dl19-passage` qrels:

  | Metric | Flags | Judgments |
  |--------|-------|-----------|
  | MAP | `-c -l 2 -m map` | binarized at grade ≥ 2 |
  | nDCG@10 | `-c -m ndcg_cut.10` | **graded** (no `-l`) |
  | Recall@1000 | `-c -l 2 -m recall.1000` | binarized at grade ≥ 2 |

  The `-l 2` / graded asymmetry is required by the brief and is easy to get wrong — MAP and Recall
  binarize, nDCG@10 does not.

These are imported by the per-stage eval driver (`src/run_eval.py`).

---

## Phase 4 — Stage 1: zero-shot baseline

Generates the first results row. `src/generate.py` loads the model and generates pseudo-documents;
`src/run_eval.py` runs the full pipeline (generate → reformulate → BM25 → trec_eval) for one config.

```bash
# on a GPU node (A6000 recommended)
source scripts/activate_cslab.sh
python -m src.run_eval --model-config configs/zeroshot.yaml --threads 8
# or as a batch job:
sbatch scripts/slurm/eval_dl19.sbatch --model-config configs/zeroshot.yaml
```

Artifacts land in `$Q2D_CACHE_ROOT/runs/zeroshot/` (scratch): `pseudodocs.jsonl`, `topics.tsv`,
`run.txt`, `metrics.json`. The driver prints MAP / nDCG@10 / Recall@1000.

**Model choice (justified).** `Qwen/Qwen2.5-1.5B-Instruct` — the A6000 (49 GB) runs it easily and it
yields more coherent pseudo-documents than the 0.5B, which drives BM25 expansion quality. The verbatim
prompt is wrapped in the model's chat template. Model and decoding are config-driven (`configs/zeroshot.yaml`).

**Decoding (justified).** Greedy (`do_sample=false`) for deterministic, reproducible eval generation,
capped at 128 new tokens per the brief; temperature/top-p are inactive at eval. (Stage 3 uses sampling
for diverse DPO candidates — `Generator.sample_candidates`.)

---

## Phase 5 — Stage 2: supervised fine-tuning (SFT)

LoRA fine-tune the model so that, given the verbatim prompt, it generates the query's judged-relevant
passage. Training wraps inputs in the **same chat-template prompt used at inference** and computes loss
**only on the completion** (the passage), so training and generation are consistent.

```bash
# train (A6000) — batch job
sbatch scripts/slurm/train_sft.sbatch
#   or interactively:
python -m src.train_sft --config configs/sft.yaml

# evaluate the SFT checkpoint with the IDENTICAL pipeline
python -m src.run_eval --model-config configs/eval_sft.yaml --threads 8
```

The LoRA adapter + tokenizer are saved to `$Q2D_CACHE_ROOT/models/sft` (scratch). `run_eval` loads the
base model and merges the adapter, then runs the same generate → reformulate → BM25 → trec_eval path.

**Hyperparameters (justified in `configs/sft.yaml`).** LoRA r=16/α=32 on the attention + MLP
projections; lr 2.5e-4, 1 epoch over 100K query→passage pairs, effective batch 64, max seq len 512, bf16.
LoRA (not full fine-tuning) is the lightweight-budget choice the brief implies and trains in well under
an hour on the A6000; 1 epoch is enough to shift generation toward passage-style text without
overfitting.

---

## Phase 6 — Stage 3: DPO with retrieval feedback

Starting from the SFT checkpoint, optimize the model to prefer pseudo-docs that retrieve the gold
passage better under BM25.

```bash
# build pairs + DPO-train (4090), then eval
sbatch scripts/slurm/train_dpo.sbatch
#   or step by step:
python -m src.build_dpo_pairs --config configs/dpo.yaml    # sample + BM25-score -> pairs.dpo.jsonl
python -m src.train_dpo        --config configs/dpo.yaml   # DPOTrainer from the SFT checkpoint
python -m src.run_eval --model-config configs/eval_dpo.yaml --threads 8
```

**Preference criterion (explicit).** For each DPO query we sample N=6 candidate pseudo-docs
(temperature 0.9, top-p 0.95), reformulate each, and run BM25. A candidate's score is the
**reciprocal rank** of the gold passage in the top-100 hits (0 if absent). **Chosen** = highest
reciprocal rank, **rejected** = lowest — i.e. the generation that retrieves the gold passage nearer
the top is preferred.

**Degenerate-case handling (explicit).** If all N candidates tie on reciprocal rank — including when
none retrieve the gold passage (all 0) or all retrieve it equally — there is no usable preference
signal, so the query is **skipped**. Otherwise the pair is best-vs-worst.

**Efficiency.** Candidate scoring uses an in-process `LuceneSearcher` (index loaded once) rather than
a subprocess per candidate. DPO trains a LoRA adapter on top of the merged SFT model; the final merged
model is saved to `$Q2D_CACHE_ROOT/models/dpo` and evaluated with the identical deterministic pipeline.

**Sizes (justified).** DPO is the expensive stage (N generations + N BM25 runs per query), so we start
with 3000 queries × 6 candidates — a deliberate compute trade-off, config-driven for scaling up. Of the
3000 processed queries, **2,313 produced usable preference pairs** and 687 were skipped as degenerate
(all candidates tied on reciprocal rank — see `data_processed/dpo_pairs.meta.json`).

---

## Reproduction (end-to-end)

### Clean-clone checklist (run on a GPU node)

```bash
# 0. clone + environment (Python 3.12 target, Java 21, CUDA torch) on a GPU node
git clone https://github.com/Shubh8434/query2doc-msmarco.git query2doc && cd query2doc
bash scripts/setup_env_cslab.sh
source scripts/activate_cslab.sh
python scripts/verify_env.py                 # all checks pass

# 1. data (MS MARCO via ir_datasets -> scratch) + verify
Q2D_ACCEPT_MSMARCO_TERMS=1 bash scripts/download_data.sh
python scripts/verify_data.py                # all 6 checks pass

# 2. (fast) verify the WHOLE pipeline reproduces end-to-end at tiny scale (~minutes)
bash scripts/smoke_test.sh                   # env -> splits -> SFT -> DPO -> eval

# 3. (full) real runs
bash scripts/build_splits.sh                                     # Phase 2
python -m src.run_eval --model-config configs/zeroshot.yaml      # Stage 1
python -m src.train_sft --config configs/sft.yaml                # Stage 2 train
python -m src.run_eval --model-config configs/eval_sft.yaml      # Stage 2 eval
python -m src.build_dpo_pairs --config configs/dpo.yaml          # Stage 3 pairs
python -m src.train_dpo --config configs/dpo.yaml                # Stage 3 train
python -m src.run_eval --model-config configs/eval_dpo.yaml      # Stage 3 eval
```

On the SLURM cluster, steps 2–3 can be submitted as batch jobs (see `scripts/slurm/`).
`scripts/smoke_test.sh` uses `configs/smoke/*.yaml` and separate `*_smoke` tags, so it never
overwrites real splits, checkpoints, or results — it only confirms the pipeline runs.

### Retrieval & evaluation reference (Appendix A)

```bash
# BM25 run on the reformulated topics file
python -m pyserini.search.lucene \
  --threads 16 --batch-size 128 \
  --index msmarco-v1-passage \
  --topics reformulated_queries.tsv \
  --output run.msmarco-v1-passage.bm25-default.dl19.txt \
  --bm25 --k1 0.9 --b 0.4

# Evaluation (qrels reference 'dl19-passage' stays unchanged)
python -m pyserini.eval.trec_eval -c -l 2 -m map          dl19-passage run.msmarco-v1-passage.bm25-default.dl19.txt
python -m pyserini.eval.trec_eval -c    -m ndcg_cut.10    dl19-passage run.msmarco-v1-passage.bm25-default.dl19.txt
python -m pyserini.eval.trec_eval -c -l 2 -m recall.1000  dl19-passage run.msmarco-v1-passage.bm25-default.dl19.txt
```

MAP and Recall pass `-l 2` to binarize graded judgments at relevance grade ≥ 2; nDCG@10 uses the
graded judgments directly.

---

## Results

| Configuration | MAP | nDCG@10 | Recall@1000 |
|---------------|-----|---------|-------------|
| Zero-shot     | 0.3698 | 0.5671 | 0.8384   |
| SFT           | 0.3822 | 0.5710 | 0.8512   |
| SFT + DPO     | 0.3807 | 0.5773 | 0.8390   |

Raw per-configuration metrics (with decoding provenance) are committed under
[`results/`](results/) as `zeroshot.metrics.json`, `sft.metrics.json`, and `dpo.metrics.json`.
Full analysis of the trade-offs is in [`report/technical_report.md`](report/technical_report.md).

---

## License / attribution

MS MARCO data is subject to its own terms and license. This repository's code is for the assignment;
model weights follow their respective open-weight licenses (e.g. Qwen2.5, Gemma).
