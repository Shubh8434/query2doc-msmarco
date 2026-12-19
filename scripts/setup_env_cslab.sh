#!/usr/bin/env bash
# ============================================================================
# setup_env_cslab.sh — build the project environment on the UofT CS SLURM cluster.
#
# The CS lab recommends Python virtual environments (not conda) for GPU tooling,
# so this uses `python -m venv`. It:
#   1. creates a venv under the project (or $PROJECT_VENV),
#   2. installs the matching CUDA PyTorch wheel (auto-detected from nvidia-smi),
#   3. installs Pyserini + the rest of requirements.txt,
#   4. provisions a local OpenJDK 21 if Java 21 isn't already on PATH
#      (Pyserini/Anserini require Java 21).
#
# RUN THIS ON A GPU NODE so CUDA detection sees a real driver, e.g.:
#   srun --partition=gpunodes -c 4 --mem=16G --gres=gpu:1 -t 60 \
#        --pty bash --login
#   bash scripts/setup_env_cslab.sh
#
# Then, in any job:
#   source scripts/activate_cslab.sh
#   python scripts/verify_env.py
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------------------------------------------------------
# Resolve scratch FIRST. Home dirs on the CS cluster are quota-limited (a few GB)
# and cannot hold the venv + PyTorch/CUDA libs (several GB). Put the venv, the
# local JDK, the pip cache, and TMPDIR on scratch. scratch.sh exports
# Q2D_CACHE_ROOT (under /scratch/scratch-space/expires-*).
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/scratch.sh"

if [ -n "${Q2D_CACHE_ROOT:-}" ]; then
  ENV_ROOT="${Q2D_CACHE_ROOT}/env"
else
  echo "WARNING: no scratch found; falling back to HOME. This may hit the disk quota." >&2
  ENV_ROOT="${HOME}/.query2doc-env"
fi
mkdir -p "${ENV_ROOT}"

VENV_DIR="${PROJECT_VENV:-${ENV_ROOT}/.venv-cslab}"
JDK_VERSION="21.0.5+11"                 # Temurin build used if no system Java 21
JDK_DIR="${PROJECT_JDK:-${ENV_ROOT}/jdk21}"

# Keep pip's cache and build temp off the home quota too.
export PIP_CACHE_DIR="${ENV_ROOT}/pip-cache"
export TMPDIR="${ENV_ROOT}/tmp"
mkdir -p "${PIP_CACHE_DIR}" "${TMPDIR}"
echo ">>> Environment root (on scratch): ${ENV_ROOT}"

echo ">>> [1/5] Creating Python venv at ${VENV_DIR} ..."
# Prefer python3.12 if available (Pyserini target), else fall back to python3.
PY=python3
if command -v python3.12 >/dev/null 2>&1; then PY=python3.12; fi
echo "    using interpreter: $(command -v $PY) ($($PY --version 2>&1))"
$PY -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel

echo ">>> [2/5] Detecting CUDA version to pick the right PyTorch wheel ..."
CUDA_TAG="cu128"   # safe default: newest stable PyTorch CUDA wheel
if command -v nvidia-smi >/dev/null 2>&1; then
  # e.g. "CUDA Version: 12.4" -> 124
  # 'CUDA Version' from nvidia-smi is the DRIVER's max supported runtime, not a
  # requirement. PyTorch wheels bundle their own runtime; we only need the driver
  # to be >= the wheel's runtime (it always is here). So we map the driver's
  # reported major.minor to the newest STABLE PyTorch wheel it can run.
  CUDA_RAW="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]\).*/\1/p' | head -1)"
  if [ -n "${CUDA_RAW:-}" ]; then
    MAJ="${CUDA_RAW%%.*}"; MIN="${CUDA_RAW##*.}"
    # 10#.. forces base-10 (avoids octal errors on values like 08/09).
    CUDA_NUM=$(( 10#$MAJ * 100 + 10#$MIN ))
    if   [ "$CUDA_NUM" -ge 1208 ]; then CUDA_TAG="cu128"   # driver supports >=12.8 (incl. CUDA 13.x)
    elif [ "$CUDA_NUM" -ge 1206 ]; then CUDA_TAG="cu126"
    elif [ "$CUDA_NUM" -ge 1201 ]; then CUDA_TAG="cu121"
    else                                CUDA_TAG="cu118"
    fi
    echo "    nvidia-smi reports CUDA ${CUDA_RAW} (driver max) -> PyTorch wheel ${CUDA_TAG}"
  else
    echo "    could not parse CUDA version; defaulting to ${CUDA_TAG}"
  fi
else
  echo "    WARNING: nvidia-smi not found (are you on a GPU node?); defaulting to ${CUDA_TAG}"
fi

echo ">>> [3/5] Installing PyTorch (${CUDA_TAG}) first ..."
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo ">>> [4/5] Installing Pyserini + remaining requirements ..."
pip install -r requirements.txt

echo ">>> [5/5] Ensuring Java 21 is available for Pyserini/Anserini ..."
java_major() { java -version 2>&1 | sed -n 's/.*version "\{0,1\}\([0-9][0-9]*\).*/\1/p' | head -1; }
NEED_JDK=1
if command -v java >/dev/null 2>&1 && [ "$(java_major)" = "21" ]; then
  echo "    system Java 21 found: $(command -v java)"
  NEED_JDK=0
fi
if [ "$NEED_JDK" = "1" ]; then
  if [ ! -d "${JDK_DIR}" ]; then
    echo "    no Java 21 on PATH; downloading a local Temurin JDK ${JDK_VERSION} ..."
    ARCH="$(uname -m)"; case "$ARCH" in x86_64) A=x64;; aarch64|arm64) A=aarch64;; *) A=x64;; esac
    ENC="${JDK_VERSION/+/%2B}"
    URL="https://github.com/adoptium/temurin21-binaries/releases/download/jdk-${ENC}/OpenJDK21U-jdk_${A}_linux_hotspot_${JDK_VERSION/+/_}.tar.gz"
    mkdir -p "${JDK_DIR}"
    echo "    fetching: ${URL}"
    curl -fsSL "${URL}" | tar -xz -C "${JDK_DIR}" --strip-components=1
  fi
  echo "    local JDK ready at ${JDK_DIR}"
fi

echo ""
echo ">>> Done. Activate the environment in every job with:"
echo "      source scripts/activate_cslab.sh"
echo "      python scripts/verify_env.py"
