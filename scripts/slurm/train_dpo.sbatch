#!/usr/bin/env bash
#SBATCH --job-name=q2d-dpo
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090         # DPO holds policy+ref model -> prefer >=24GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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

# --- DPO training (src/train_dpo.py is added in Phase 6) ---
python -m src.train_dpo \
  --config configs/dpo.yaml \
  "$@"
