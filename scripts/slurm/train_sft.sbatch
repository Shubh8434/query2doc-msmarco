#!/usr/bin/env bash
#SBATCH --job-name=q2d-sft
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_A6000        # 49GB; batch 128 in configs/sft.yaml NEEDS this card
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G                      # <=31900MB cap on A4500/A4000/A2000 nodes (32G is rejected there)
#SBATCH --time=1-00:00:00             # 1 day; raise with -t up to 5-00:00:00 (cluster max)
#SBATCH --output=runs/slurm-%x-%j.out
#SBATCH --error=runs/slurm-%x-%j.err
# ----------------------------------------------------------------------------
# Stage 2 — Supervised fine-tuning on the UofT CS SLURM cluster.
#
# Submit from a comps[0-3].cs login host, from the PROJECT ROOT:
#   sbatch scripts/slurm/train_sft.sbatch
#
# Pick a different GPU by overriding the constraint at submit time, e.g.:
#   sbatch --constraint=RTX_4090  scripts/slurm/train_sft.sbatch   # 24GB
#   sbatch --constraint=RTX_A6000 scripts/slurm/train_sft.sbatch   # 49GB (largest)
#
# GPU / VRAM guide (single GPU per node on this cluster):
#   RTX_A6000 49GB  | RTX_4090 24GB | RTX_A4500 20GB | RTX_A4000 16GB
#   RTX_A2000 12GB  | RTX_2080/2070 8GB
#   0.5B LoRA fits ~8-12GB; 1.5B LoRA comfortable on 16-24GB; QLoRA shrinks further.
#
# NOTE: do NOT add --get-user-env or --export=ALL,... ; both break jobs on this cluster.
# ----------------------------------------------------------------------------
set -euo pipefail

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi -L || true

# Activate venv + Java 21 + scratch caches.
source scripts/activate_cslab.sh

python scripts/verify_env.py

# reduce CUDA memory fragmentation on tight-VRAM cards (e.g. 12GB A2000)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- Stage 2 SFT: LoRA fine-tune on pairs.sft.tsv ---
python -m src.train_sft \
  --config configs/sft.yaml \
  "$@"
