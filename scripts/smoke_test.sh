#!/usr/bin/env bash
# ============================================================================
# smoke_test.sh — fast end-to-end reproduction check of the full pipeline.
#
# Runs every stage at TINY scale (minutes, not hours) so a fresh clone can be
# verified to reproduce: env -> data -> splits -> SFT -> DPO pairs -> DPO -> eval.
# Uses configs/smoke/*.yaml and the 'processed_smoke' / '*_smoke' tags, so it
# NEVER overwrites the real splits, checkpoints, or results.
#
# Prerequisites (same as a real run):
#   * on a GPU node (scratch mounted + CUDA)
#   * MS MARCO data already downloaded (scripts/download_data.sh) and verified
#
# Usage:
#   source scripts/activate_cslab.sh
#   bash scripts/smoke_test.sh
# ============================================================================
set -uo pipefail

PASS=0; FAIL=0
step() {
  local name="$1"; shift
  echo ""
  echo "=================================================================="
  echo ">>> SMOKE STEP: ${name}"
  echo "=================================================================="
  if "$@"; then
    echo "   [PASS] ${name}"; PASS=$((PASS+1))
  else
    echo "   [FAIL] ${name}"; FAIL=$((FAIL+1))
    echo ">>> aborting smoke test on first failure."
    summary; exit 1
  fi
}
summary() {
  echo ""
  echo "=================================================================="
  echo ">>> SMOKE TEST SUMMARY: ${PASS} passed, ${FAIL} failed"
  echo "=================================================================="
}

export PYTHONUNBUFFERED=1

if [ -z "${Q2D_DATA_DIR:-}" ]; then
  echo "ERROR: environment not active. Run 'source scripts/activate_cslab.sh' first." >&2
  exit 2
fi

# 1. environment
step "verify environment"      python scripts/verify_env.py
# 2. data present + loadable (index/topics/qrels)
step "verify data"             python scripts/verify_data.py
# 3. tiny disjoint splits -> processed_smoke/
step "build tiny splits"       python -m src.data --config configs/smoke/data_smoke.yaml
# 4. tiny SFT
step "SFT (tiny)"              python -m src.train_sft --config configs/smoke/sft_smoke.yaml
# 5. tiny DPO preference pairs
step "build DPO pairs (tiny)"  python -m src.build_dpo_pairs --config configs/smoke/dpo_smoke.yaml
# 6. tiny DPO train
step "DPO train (tiny)"        python -m src.train_dpo --config configs/smoke/dpo_smoke.yaml
# 7. eval both fine-tuned smoke models (full DL19 eval; it's only 43 queries)
step "eval SFT (tiny)"         python -m src.run_eval --model-config configs/smoke/eval_sft_smoke.yaml --threads 8
step "eval DPO (tiny)"         python -m src.run_eval --model-config configs/smoke/eval_dpo_smoke.yaml --threads 8

summary
echo ">>> Reproduction smoke test PASSED — the full pipeline runs end-to-end."
echo ">>> (These are tiny-scale sanity runs; real results use the top-level configs.)"
