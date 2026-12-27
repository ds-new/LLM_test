#!/usr/bin/env bash
# Same-compute baseline: Pythia-410M checkpoints scored by scripts/eval_model.sh, the evaluation lm05b gets.
# Pythia steps hold 2,097,152 tokens (1024 x 2048): step14000 = 29.4B tokens (the tokens of lm05b's 30B run),
# step19000 = 39.8B (about the same 6*N*D compute: 405.3M x 39B vs 527.5M x 30B), step143000 = 300B (final).
# Download first with lm05b_agents/download_pythia.py (or any copy laid out as <root>/<revision>/).
#   EVAL_GPU=1 bash scripts/eval_baseline_pythia.sh [ROOT] [REVISIONS...]
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-/root/autodl-tmp/models/pythia-410m}; shift || true
REVS=("$@"); [ ${#REVS[@]} -gt 0 ] || REVS=(step14000 step19000 step143000)
OUT=${EVAL_OUT:-/root/autodl-tmp/eval}
rc=0
for r in "${REVS[@]}"; do
  echo "[baseline] pythia-410m $r"
  bash scripts/eval_model.sh hf "$ROOT/$r" "$OUT/pythia-410m_$r" "$ROOT/main" || rc=1
done
exit $rc
