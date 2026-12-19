# ============================================================================
# activate_cslab.sh — source this at the top of every CS-lab job (srun/sbatch).
#
#   source scripts/activate_cslab.sh
#
# It:
#   1. activates the project venv (.venv-cslab),
#   2. puts a local OpenJDK 21 on PATH / JAVA_HOME if the system lacks Java 21,
#   3. points HuggingFace + Pyserini caches at expiring scratch space so the
#      multi-GB MS MARCO corpus, BM25 index, and model weights do NOT fill your
#      quota-limited home directory.
#
# NOTE: this is meant to be *sourced*, not executed, so it does not use `set -e`.
# ============================================================================

# --- resolve project root (dir containing this script's parent) ---
_THIS="${BASH_SOURCE[0]:-$0}"
_SCRIPTS_DIR="$(cd "$(dirname "${_THIS}")" && pwd)"
PROJECT_ROOT="$(cd "${_SCRIPTS_DIR}/.." && pwd)"

# --- 1. scratch-space caches FIRST (defines Q2D_CACHE_ROOT) ---
# Home dirs are quota-limited, so the venv, local JDK, and all caches live on
# scratch. scratch.sh resolves the furthest-out /scratch/scratch-space/expires-*
# dir (proper date parsing) and exports Q2D_CACHE_ROOT plus HF_HOME /
# HUGGINGFACE_HUB_CACHE / HF_DATASETS_CACHE / PYSERINI_CACHE / Q2D_DATA_DIR.
# shellcheck disable=SC1091
source "${_SCRIPTS_DIR}/scratch.sh"

# Where setup_env_cslab.sh placed the venv + JDK (scratch if available).
if [ -n "${Q2D_CACHE_ROOT:-}" ]; then
  ENV_ROOT="${Q2D_CACHE_ROOT}/env"
else
  ENV_ROOT="${HOME}/.query2doc-env"
fi

# --- 2. venv ---
VENV_DIR="${PROJECT_VENV:-${ENV_ROOT}/.venv-cslab}"
if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
else
  echo "activate_cslab: venv not found at ${VENV_DIR}. Run scripts/setup_env_cslab.sh first." >&2
fi

# --- 3. Java 21 ---
_java_major() { java -version 2>&1 | sed -n 's/.*version "\{0,1\}\([0-9][0-9]*\).*/\1/p' | head -1; }
JDK_DIR="${PROJECT_JDK:-${ENV_ROOT}/jdk21}"
if ! command -v java >/dev/null 2>&1 || [ "$(_java_major)" != "21" ]; then
  if [ -d "${JDK_DIR}" ]; then
    export JAVA_HOME="${JDK_DIR}"
    export PATH="${JAVA_HOME}/bin:${PATH}"
  fi
fi

# --- thread hint for Pyserini/BM25 ---
export JAVA_OPTS="${JAVA_OPTS:-} -Xmx8g"

echo "activate_cslab: python=$(command -v python) java=$(command -v java 2>/dev/null || echo none)"
