#!/usr/bin/env bash
# ============================================================================
# setup_env.sh — create the `query2doc` conda environment in the correct order.
#
# Pyserini/Anserini require Python 3.12 + Java 21, and the Pyserini docs
# recommend installing the JVM, PyTorch, and Faiss BEFORE installing Pyserini.
# This script enforces that order.
#
# Target machine: Apple Silicon (arm64) macOS. No CUDA; PyTorch uses the MPS
# backend. On an NVIDIA machine, replace the torch install with a CUDA wheel.
#
# Usage:
#   bash scripts/setup_env.sh
#   conda activate query2doc
#   python scripts/verify_env.py
# ============================================================================
set -euo pipefail

ENV_NAME="query2doc"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Install Miniconda/Miniforge first." >&2
  exit 1
fi

# Make `conda activate` work inside a non-interactive shell.
eval "$(conda shell.bash hook)"

echo ">>> [1/4] Creating env '${ENV_NAME}' with Python 3.12, OpenJDK 21, faiss-cpu ..."
conda create -y -n "${ENV_NAME}" -c conda-forge python=3.12 openjdk=21 faiss-cpu

conda activate "${ENV_NAME}"

echo ">>> [2/4] Installing PyTorch first (MPS-enabled default wheel on arm64) ..."
pip install --upgrade pip
pip install "torch>=2.2"

echo ">>> [3/4] Installing Pyserini + remaining requirements ..."
# requirements.txt also lists torch; it is already satisfied by the step above.
pip install -r requirements.txt

echo ">>> [4/4] Verifying JAVA_HOME points at the conda OpenJDK 21 ..."
# Pyserini reads JAVA_HOME; conda's openjdk sets it within the env.
echo "JAVA_HOME=${JAVA_HOME:-<unset — will default to conda env JVM>}"
java -version 2>&1 | head -1

echo ""
echo ">>> Done. Next:"
echo "    conda activate ${ENV_NAME}"
echo "    python scripts/verify_env.py"
