#!/usr/bin/env bash
# ============================================================================
# interactive_gpu.sh — grab an interactive GPU shell on the CS cluster for
# setup / debugging (e.g. to run scripts/setup_env_cslab.sh the first time).
#
# Run from a comps[0-3].cs login host:
#   bash scripts/slurm/interactive_gpu.sh                 # default: A4500, 4c/32G/2h
#   GPU=RTX_4090 HOURS=4 bash scripts/slurm/interactive_gpu.sh
#
# Billing reminder: you are charged for the WHOLE session (GPU = 16x CPU rate),
# and idle interactive jobs are killed after 10h. Exit as soon as you're done.
# ============================================================================
set -euo pipefail

GPU="${GPU:-RTX_A4500}"
CORES="${CORES:-4}"
MEM="${MEM:-32G}"
HOURS="${HOURS:-2}"

echo ">>> Requesting interactive GPU shell: ${GPU}, ${CORES} cores, ${MEM} RAM, ${HOURS}h"
exec srun \
  --partition=gpunodes \
  --gres=gpu:1 \
  --constraint="${GPU}" \
  -c "${CORES}" \
  --mem="${MEM}" \
  -t "${HOURS}:00:00" \
  --pty bash --login
