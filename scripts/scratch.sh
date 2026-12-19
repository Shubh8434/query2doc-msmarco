# ============================================================================
# scratch.sh — resolve CS-lab scratch space and export project cache paths.
#
# Source this (directly or via activate_cslab.sh):
#   source scripts/scratch.sh
#
# UofT CS scratch dirs are /scratch/scratch-space/expires-YYYY-Mon-DD and rotate
# every ~15 days (there is always one with >5 days left). We pick the directory
# with the LATEST expiry by parsing the date properly — a plain `sort` is wrong
# because the month is an alphabetic abbreviation (Apr < Aug < Dec < Feb ...).
#
# Exports (only if a usable scratch dir is found):
#   Q2D_SCRATCH             chosen /scratch/scratch-space/expires-* dir
#   Q2D_CACHE_ROOT          <scratch>/<user>/query2doc
#   HF_HOME, HUGGINGFACE_HUB_CACHE, HF_DATASETS_CACHE, PYSERINI_CACHE
#   Q2D_DATA_DIR            where Phase 1 downloads MS MARCO
#
# Override by exporting Q2D_SCRATCH yourself before sourcing.
# ============================================================================

# Map a 3-letter month to its number (01..12). Echoes "" on no match.
_q2d_month_num() {
  case "$1" in
    Jan) echo 01;; Feb) echo 02;; Mar) echo 03;; Apr) echo 04;;
    May) echo 05;; Jun) echo 06;; Jul) echo 07;; Aug) echo 08;;
    Sep) echo 09;; Oct) echo 10;; Nov) echo 11;; Dec) echo 12;;
    *) echo "";;
  esac
}

# Pick the expires-* dir with the furthest-out date.
_q2d_pick_scratch() {
  local base="/scratch/scratch-space" best="" best_key="00000000"
  [ -d "$base" ] || return 1
  local d name y mon dd mm key
  for d in "$base"/expires-*; do
    [ -d "$d" ] || continue
    name="$(basename "$d")"                       # expires-2026-Oct-02
    y="$(echo "$name"  | cut -d- -f2)"
    mon="$(echo "$name" | cut -d- -f3)"
    dd="$(echo "$name" | cut -d- -f4)"
    mm="$(_q2d_month_num "$mon")"
    [ -n "$y" ] && [ -n "$mm" ] && [ -n "$dd" ] || continue
    key="$(printf '%04d%02d%02d' "$y" "$((10#$mm))" "$((10#$dd))")"
    if [ "$key" \> "$best_key" ]; then best_key="$key"; best="$d"; fi
  done
  [ -n "$best" ] || return 1
  echo "$best"
}

if [ -z "${Q2D_SCRATCH:-}" ]; then
  Q2D_SCRATCH="$(_q2d_pick_scratch || true)"
fi

if [ -n "${Q2D_SCRATCH:-}" ] && [ -d "${Q2D_SCRATCH}" ]; then
  export Q2D_SCRATCH
  export Q2D_CACHE_ROOT="${Q2D_SCRATCH}/${USER}/query2doc"
  export HF_HOME="${Q2D_CACHE_ROOT}/hf"
  export HUGGINGFACE_HUB_CACHE="${Q2D_CACHE_ROOT}/hf/hub"
  export HF_DATASETS_CACHE="${Q2D_CACHE_ROOT}/hf/datasets"
  export PYSERINI_CACHE="${Q2D_CACHE_ROOT}/pyserini"
  export Q2D_DATA_DIR="${Q2D_CACHE_ROOT}/data"
  mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" \
           "${PYSERINI_CACHE}" "${Q2D_DATA_DIR}"

  # Warn if the chosen scratch expires soon (parse date, compare to today).
  _exp="$(basename "${Q2D_SCRATCH}" | sed 's/^expires-//')"   # 2026-Oct-02
  _exp_epoch="$(date -d "${_exp//-/ }" +%s 2>/dev/null || true)"   # GNU date (Linux)
  if [ -n "${_exp_epoch:-}" ]; then
    _now="$(date +%s)"; _days=$(( (_exp_epoch - _now) / 86400 ))
    echo "scratch: ${Q2D_SCRATCH} (expires in ~${_days} days) -> caches under ${Q2D_CACHE_ROOT}"
    if [ "${_days}" -lt 5 ]; then
      echo "  WARNING: this scratch space expires in <5 days. Long jobs may lose data." >&2
      echo "  Re-source scripts/scratch.sh to pick a newer dir, and re-stage data if needed." >&2
    fi
  else
    echo "scratch: ${Q2D_SCRATCH} -> caches under ${Q2D_CACHE_ROOT}"
  fi
else
  echo "scratch: no /scratch/scratch-space/expires-* found." >&2
  echo "  Falling back to home-dir caches. WARNING: MS MARCO index + model weights are" >&2
  echo "  multi-GB and may exceed your home quota. Set Q2D_SCRATCH manually if needed." >&2
fi
