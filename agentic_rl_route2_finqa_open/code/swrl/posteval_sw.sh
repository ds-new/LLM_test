#!/bin/bash
# posteval_sw.sh -- greedy ScienceWorld dev evaluation of models (MODELS="name=path ..." as posteval_finrl: HF dir |
# dist iter dir | run dir). Per model: the server via bench/serve_run.sh (conversion, SGLang by tag, cleanup), the
# environment pool via sw_pool.sh, then sw_eval.py -> $OUT/<name>/{rows.jsonl,summary.json}. DRY=1 prints only.
set -u
DRY=${DRY:-0}; ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}; R2=${R2:-$ARL_ROOT/r2}
SW_DIR=${SW_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
SERVE_RUN=${SERVE_RUN:-$R2/bench/serve_run.sh}; OUT=${OUT:-$R2/eval/sw_dev}; DATA=${DATA:-$R2/data/sw/sw_dev.jsonl}
BASE_HF=${BASE_HF:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}; MODELS=${MODELS:-"base=$BASE_HF"}
SW_WORKERS=${SW_WORKERS:-32}; CONC=${CONC:-32}; PY=${PY:-python3}
case "$(basename "$DATA")" in *test*) echo "test variations are not used" >&2; exit 2 ;; esac
source "$SW_DIR/sw_pool.sh"
[ "$DRY" = 1 ] || mkdir -p "$OUT"
trap 'sw_pool_stop' EXIT
sw_pool_start "$SW_WORKERS" "$OUT/sw_pool.log" || exit 3
for kv in $MODELS; do
  M=${kv%%=*}; D=$OUT/$M
  [ -e "$D/summary.json" ] && { echo "skip $M (done)"; continue; }
  [ "$DRY" = 1 ] || mkdir -p "$D"
  CMD="$PY $SW_DIR/sw_eval.py --base-url \$ENDPOINT --data $DATA --tokenizer $BASE_HF --out $D --sw-url $SW_URL --concurrency $CONC"
  DRY=$DRY MODELS="$MODELS" OUT=$OUT BASE_HF=$BASE_HF bash "$SERVE_RUN" "$M" -- sh -c "$CMD" || { echo "eval failed: $M" >&2; exit 4; }
done
