#!/usr/bin/env bash
# ============================================================================
# download_data.sh — fetch MS MARCO Passage V1 fine-tuning data to scratch.
#
# Downloads the three things Stages 2-3 need (collection, train queries, train
# qrels) into $Q2D_DATA_DIR (resolved by scripts/scratch.sh, on scratch so it
# never touches the home quota). Resumable and integrity-checked.
#
# The TREC DL 2019 EVALUATION topics/qrels and the prebuilt BM25 index are NOT
# downloaded here — Pyserini fetches those automatically on first use
# (dl19-passage topics/qrels, and the 'msmarco-v1-passage' index into
# PYSERINI_CACHE). See scripts/verify_data.py.
#
# Usage (on a node with internet, e.g. a gpunode or comps host):
#   source scripts/activate_cslab.sh         # sets Q2D_DATA_DIR on scratch
#   Q2D_ACCEPT_MSMARCO_TERMS=1 bash scripts/download_data.sh
#
# You MUST accept the MS MARCO terms & conditions to proceed. Review them at
#   https://microsoft.github.io/msmarco/
# then set Q2D_ACCEPT_MSMARCO_TERMS=1 to acknowledge.
# ============================================================================
set -euo pipefail

BASE_URL="https://msmarco.blob.core.windows.net/msmarcoranking"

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
echo ">>> Downloading MS MARCO V1 passage data into: ${RAW}"
cd "${RAW}"

# --- helper: resumable download -----------------------------------------
fetch() {
  local url="$1" out="$2"
  if [ -f "${out}.done" ]; then
    echo "    [skip] ${out} already downloaded"
    return 0
  fi
  echo "    [get ] ${url}"
  # -C - resumes a partial file; --retry survives flaky connections.
  curl -fL --retry 5 --retry-delay 5 -C - -o "${out}" "${url}"
  touch "${out}.done"
}

# --- helper: extract a tar.gz once --------------------------------------
extract() {
  local tgz="$1" marker="$2"
  if [ -f "${marker}" ]; then
    echo "    [skip] ${tgz} already extracted"
    return 0
  fi
  echo "    [tar ] extracting ${tgz}"
  tar -xzf "${tgz}"
  [ -f "${marker}" ] || { echo "ERROR: expected ${marker} after extracting ${tgz}" >&2; exit 1; }
}

# 1) Passage collection: collection.tar.gz -> collection.tsv (passage_id \t text)
fetch "${BASE_URL}/collection.tar.gz" "collection.tar.gz"
extract "collection.tar.gz" "collection.tsv"

# 2) Queries: queries.tar.gz -> queries.train.tsv / queries.dev.tsv / queries.eval.tsv
fetch "${BASE_URL}/queries.tar.gz" "queries.tar.gz"
extract "queries.tar.gz" "queries.train.tsv"

# 3) Training qrels: qrels.train.tsv (qid \t 0 \t passage_id \t label)  [not tarred]
fetch "${BASE_URL}/qrels.train.tsv" "qrels.train.tsv"

echo ""
echo ">>> Download complete. Files in ${RAW}:"
ls -lh collection.tsv queries.train.tsv qrels.train.tsv 2>/dev/null || true
echo ""
echo ">>> Next: verify integrity + Pyserini resources:"
echo "      python scripts/verify_data.py"
