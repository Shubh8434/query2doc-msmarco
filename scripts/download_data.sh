#!/usr/bin/env bash
# ============================================================================
# download_data.sh — fetch MS MARCO Passage V1 fine-tuning data to scratch.
#
# Exports the three things Stages 2-3 need (collection, train queries, train
# qrels) into $Q2D_DATA_DIR/raw via ir_datasets. The old
# msmarco.blob.core.windows.net endpoint now rejects anonymous access (HTTP 409),
# so we use ir_datasets (the maintained standard source) instead of curl.
# Everything lands on scratch so it never touches the home quota.
#
# The TREC DL 2019 EVALUATION topics/qrels and the prebuilt BM25 index are NOT
# fetched here — Pyserini pulls those automatically on first use (dl19-passage
# topics/qrels, and the 'msmarco-v1-passage' index into PYSERINI_CACHE).
# See scripts/verify_data.py.
#
# IMPORTANT: run on a GPU node — on this cluster /scratch is mounted on the
# gpunodes, not on the comps login hosts. (The export itself is CPU/IO only, so
# a small idle card like RTX_A4500 is fine; you need not use the A6000.)
#
# Usage:
#   source scripts/activate_cslab.sh         # sets Q2D_DATA_DIR on scratch
#   Q2D_ACCEPT_MSMARCO_TERMS=1 bash scripts/download_data.sh
#
# You MUST accept the MS MARCO terms & conditions to proceed. Review them at
#   https://microsoft.github.io/msmarco/
# then set Q2D_ACCEPT_MSMARCO_TERMS=1 to acknowledge.
# ============================================================================
set -euo pipefail

# --- T&C gate ------------------------------------------------------------
if [ "${Q2D_ACCEPT_MSMARCO_TERMS:-0}" != "1" ]; then
  cat >&2 <<'EOF'
ERROR: MS MARCO terms & conditions not accepted.

The MS MARCO dataset is released under its own license. Review it at
  https://microsoft.github.io/msmarco/
and then re-run with your acknowledgement:
  Q2D_ACCEPT_MSMARCO_TERMS=1 bash scripts/download_data.sh
EOF
  exit 1
fi

# --- resolve data dir (scratch) ------------------------------------------
if [ -z "${Q2D_DATA_DIR:-}" ]; then
  echo "Q2D_DATA_DIR unset; sourcing scripts/scratch.sh ..."
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/scratch.sh"
fi
if [ -z "${Q2D_DATA_DIR:-}" ]; then
  echo "ERROR: Q2D_DATA_DIR still unset (no scratch?). Set it manually and retry." >&2
  exit 1
fi

RAW="${Q2D_DATA_DIR}/raw"
mkdir -p "${RAW}"

# Cache ir_datasets raw downloads on scratch too (defaults to ~/.ir_datasets,
# which would hit the home quota). Q2D_CACHE_ROOT is set by scratch.sh.
if [ -n "${Q2D_CACHE_ROOT:-}" ] && [ -z "${IR_DATASETS_HOME:-}" ]; then
  export IR_DATASETS_HOME="${Q2D_CACHE_ROOT}/ir_datasets"
  mkdir -p "${IR_DATASETS_HOME}"
fi

echo ">>> Exporting MS MARCO V1 passage data into: ${RAW}"
echo "    (source: ir_datasets — the old msmarco.blob endpoint is now private)"
echo "    ir_datasets cache: ${IR_DATASETS_HOME:-~/.ir_datasets}"

SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
python "${SCRIPT_DIR}/export_msmarco.py" --out-dir "${RAW}"

cd "${RAW}"
echo ""
echo ">>> Download complete. Files in ${RAW}:"
ls -lh collection.tsv queries.train.tsv qrels.train.tsv 2>/dev/null || true
echo ""
echo ">>> Next: verify integrity + Pyserini resources:"
echo "      python scripts/verify_data.py"
