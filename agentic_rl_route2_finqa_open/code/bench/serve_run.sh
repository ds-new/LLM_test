#!/bin/bash
# serve_run.sh NAME -- CMD...   Serve model NAME (posteval MODELS syntax "name=path ...": HF dir | dist iter dir |
# run dir with dist/latest_checkpointed_iteration.txt), run CMD with ENDPOINT / SERVED_MODEL set, then stop the
# server (by tag) and delete the temporary HF dir. Same resolution / conversion / MIN_FREE_GB / tag rules as
# posteval_finrl.sh (copied, not sourced: posteval runs its whole chain when sourced). DRY=1 prints only.
set -u
NAME=${1:?model name}; shift; [ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "usage: serve_run.sh NAME -- CMD..." >&2; exit 2; }
DRY=${DRY:-0}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}; R2=${R2:-$ARL_ROOT/r2}
V2PE=${V2PE:-$ARL_ROOT/v2/scripts/posteval}; ENV_ROOT=${ENV_ROOT:-/root/arl_env}
SLIME_DIR=${SLIME_DIR:-$ENV_ROOT/src/slime}; MEGATRON_DIR=${MEGATRON_DIR:-$ENV_ROOT/src/Megatron-LM}
LIB=${LIB:-$ARL_ROOT/scripts/env/lib_arl.sh}
BASE_HF=${BASE_HF:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}; MODELS=${MODELS:-"base=$BASE_HF"}
OUT=${OUT:-$R2/eval/bench}; TMPHF=$OUT/_tmp_hf; MIN_FREE_GB=${MIN_FREE_GB:-25}; CONV_THREADS=${CONV_THREADS:-1}
SGL_PORT=${SGL_PORT:-30010}; SGL_DP=${SGL_DP:-2}; SGL_MEM=${SGL_MEM:-0.85}
SGL_ARGS=(--host 127.0.0.1 --port "$SGL_PORT" --dp-size "$SGL_DP" --mem-fraction-static "$SGL_MEM" --log-level warning
          --enable-deterministic-inference)
SRC=""; for kv in $MODELS; do [ "${kv%%=*}" = "$NAME" ] && SRC=${kv#*=}; done
[ -n "$SRC" ] || { echo "model $NAME not in MODELS" >&2; exit 2; }
if [ -f "$LIB" ]; then source "$LIB"   # shellcheck disable=SC1090
elif [ "$DRY" = 1 ]; then arl_pid_alive() { kill -0 "$1" 2>/dev/null; }; arl_terminate_tagged() { :; }
else echo "missing $LIB" >&2; exit 2; fi
if [ "$DRY" != 1 ] && [ -f "$ENV_ROOT/activate.sh" ]; then source "$ENV_ROOT/activate.sh"; fi   # shellcheck disable=SC1091
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
PY=${PY:-python}; [ "$DRY" = 1 ] && PY=python3
S=$SRC
if [ ! -f "$S/config.json" ] && [ ! -f "$S/.metadata" ] && [ -f "$S/dist/latest_checkpointed_iteration.txt" ]; then
  S=$(printf '%s/dist/iter_%07d' "$S" "$(cat "$S/dist/latest_checkpointed_iteration.txt")"); fi
TAG=""; CUR_HF=""
cleanup() {
  local rc=$?
  [ -n "$TAG" ] && arl_terminate_tagged "" "ARL_EVAL_SGL_TAG=$TAG" 40 >/dev/null 2>&1
  [ -n "$CUR_HF" ] && case "$CUR_HF" in "$TMPHF"/*) rm -rf -- "$CUR_HF";; esac
  exit $rc
}
trap cleanup EXIT; trap 'exit 130' INT TERM HUP
x() { if [ "$DRY" = 1 ]; then echo "[dry] $*"; else "$@"; fi; }
if [ -f "$S/config.json" ]; then HF=$S
else
  HF=$TMPHF/${NAME}_hf
  if [ "$DRY" != 1 ]; then
    mkdir -p "$TMPHF"; CUR_HF=$HF
    free=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
    [ "$free" -ge "$MIN_FREE_GB" ] || { echo "DISK only ${free}G free" >&2; exit 4; }
    rm -rf -- "$HF"
  fi
  x env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$CONV_THREADS" PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR" nice -n 10 \
    $PY "$V2PE/dist2hf.py" --input-dir "$S" --output-dir "$HF" --origin-hf-dir "$BASE_HF" --force || exit 5
  x env CUDA_VISIBLE_DEVICES= nice -n 10 $PY "$V2PE/check_convert.py" --converted "$HF" --base "$BASE_HF" \
    --expect-trained --out "$OUT/${NAME}_convert_check.json" || exit 5
fi
export ENDPOINT="http://127.0.0.1:$SGL_PORT" SERVED_MODEL=$NAME
if [ "$DRY" = 1 ]; then
  echo "[dry] ARL_EVAL_SGL_TAG=<tag> setsid $PY -m sglang.launch_server --model-path $HF ${SGL_ARGS[*]} --served-model-name $NAME"
  echo "[dry] ENDPOINT=$ENDPOINT SERVED_MODEL=$NAME $*"; exit 0
fi
mkdir -p "$OUT"; TAG="sr-$(date +%m%d%H%M%S)-$$"
ARL_EVAL_SGL_TAG=$TAG setsid $PY -m sglang.launch_server --model-path "$HF" "${SGL_ARGS[@]}" --served-model-name "$NAME" \
  > "$OUT/${NAME}_sglang.log" 2>&1 < /dev/null & PID=$!
t0=$(date +%s)
until curl -s -m 5 "$ENDPOINT/health_generate" >/dev/null 2>&1; do
  arl_pid_alive "$PID" || { echo "sglang died (see $OUT/${NAME}_sglang.log)" >&2; TAG=""; exit 7; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "sglang not ready in 900s" >&2; exit 7; }
  sleep 5
done
"$@"
