#!/usr/bin/env bash
# ============================================================================
# build_splits.sh — Phase 2: build disjoint SFT/DPO/dev query splits.
#
# Run on a GPU node (scratch is mounted there, and get_topics needs Pyserini):
#   source scripts/activate_cslab.sh
#   bash scripts/build_splits.sh                 # uses configs/data.yaml
#   bash scripts/build_splits.sh --config configs/data.yaml
#
# Writes splits into $Q2D_DATA_DIR/processed (scratch) and prints sizes +
# disjointness assertions. Safe to re-run (deterministic given the seed).
# ============================================================================
set -euo pipefail

if [ -z "${Q2D_DATA_DIR:-}" ]; then
  echo "Q2D_DATA_DIR unset; run 'source scripts/activate_cslab.sh' first." >&2
  exit 2
fi

echo ">>> Building query splits (writing to ${Q2D_DATA_DIR}/processed)"
python -m src.data "$@"

echo ""
echo ">>> Split files:"
ls -lh "${Q2D_DATA_DIR}/processed"/{queries,qrels,pairs}.*.tsv 2>/dev/null || true
echo ""
echo ">>> Metadata (splits.meta.json):"
cat "${Q2D_DATA_DIR}/processed/splits.meta.json" 2>/dev/null || true
