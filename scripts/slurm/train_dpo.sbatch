#!/usr/bin/env bash
#SBATCH --job-name=q2d-dpo
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090         # >=24GB; override e.g. --constraint=RTX_A6000
#SBATCH --cpus-per-task=8             # more threads for BM25 candidate scoring + eval
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00             # DPO (sampling + BM25 scoring + train) is heavier
#SBATCH --output=runs/slurm-%x-%j.out
#SBATCH --error=runs/slurm-%x-%j.err
# ----------------------------------------------------------------------------
# Stage 3 — DPO with retrieval feedback, starting from the SFT checkpoint.
#
# Submit from the PROJECT ROOT on a comps host:
#   sbatch scripts/slurm/train_dpo.sbatch
#
# DPO keeps a policy AND a reference model in memory, so it needs more VRAM than
# SFT. Prefer RTX_4090 (24GB) or RTX_A6000 (49GB); use QLoRA for smaller cards:
#   sbatch --constraint=RTX_A6000 scripts/slurm/train_dpo.sbatch
#
# Candidate sampling + per-candidate BM25 retrieval also uses Pyserini, so Java 21
# must be present (activate_cslab.sh handles this).
# Reminder: never use --get-user-env or --export=ALL,... on this cluster.
# ----------------------------------------------------------------------------
set -euo pipefail

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || true

source scripts/activate_cslab.sh
python scripts/verify_env.py

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# -u = unbuffered stdout, so progress (N/3000 ...) streams to the log live
# instead of being block-buffered until the job ends.
export PYTHONUNBUFFERED=1

# --- Stage 3 end-to-end: build pairs -> DPO train -> evaluate on DL19 ---
# (1) sample candidates + BM25-score -> pairs.dpo.jsonl
python -u -m src.build_dpo_pairs --config configs/dpo.yaml
# (2) DPO train from the SFT checkpoint
python -u -m src.train_dpo --config configs/dpo.yaml
# (3) evaluate the resulting model on TREC DL 2019 (writes metrics.json)
python -u -m src.run_eval --model-config configs/eval_dpo.yaml \
  --threads "${SLURM_CPUS_PER_TASK:-8}"
