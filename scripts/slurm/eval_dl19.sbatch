#!/usr/bin/env bash
#SBATCH --job-name=q2d-eval
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_A4500        # eval generation is light; a 16-20GB card is plenty
#SBATCH --cpus-per-task=8             # BM25 search benefits from more threads
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm-%x-%j.out
#SBATCH --error=runs/slurm-%x-%j.err
# ----------------------------------------------------------------------------
# Evaluation on TREC DL 2019 for ONE configuration (zero-shot / SFT / SFT+DPO).
#
# Runs the full pipeline in a single job so the model is loaded once:
#   generate pseudo-docs (GPU, deterministic) -> Query2Doc reformulation ->
#   BM25 search (Pyserini, Java 21, CPU threads) -> trec_eval (MAP/nDCG@10/R@1000)
#
# Submit from the PROJECT ROOT, choosing the model/config to evaluate:
#   sbatch scripts/slurm/eval_dl19.sbatch --model-config configs/zeroshot.yaml
#   sbatch scripts/slurm/eval_dl19.sbatch --model-config configs/eval_sft.yaml
#   sbatch scripts/slurm/eval_dl19.sbatch --model-config configs/eval_dpo.yaml
#
# BM25 params are fixed by the brief: --k1 0.9 --b 0.4, depth 1000.
# Never use --get-user-env or --export=ALL,... on this cluster.
# ----------------------------------------------------------------------------
set -euo pipefail

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || true

source scripts/activate_cslab.sh
python scripts/verify_env.py

# --- end-to-end eval: generate -> reformulate -> BM25 -> trec_eval ---
# pass the config on submit, e.g.:  sbatch eval_dl19.sbatch --model-config configs/zeroshot.yaml
python -m src.run_eval \
  --threads "${SLURM_CPUS_PER_TASK:-8}" \
  "$@"
