#!/bin/bash
# final_eval.sh -- post-hoc evaluation of Text-to-SQL models through the TRAINING code path (arl_eval).
#
#   final_eval.sh [options] NAME=PATH [NAME=PATH ...]
#     PATH = HF model dir (has config.json)  or  slime torch_dist iteration dir (has .metadata, e.g.
#            /root/autodl-tmp/arl/ckpt/sqlrl_A_s1234/dist/iter_0000029)
#   options:
#     --sets val,dev        datasets (default val,dev). val=val_nonempty.jsonl dev=dev.jsonl test=test.jsonl
#     --with-test           also evaluate test (test is refused without this flag)
#     --out DIR             output root (default $ARL_ROOT/eval/final)
#     --dry                 print what would run (conversion, SGLang, eval commands, skips) and exit
#     --keep-hf             keep converted HF dirs (default: delete after the model is done)
#   env: SGL_PORT=30100 SGL_DP=2 SGL_MEM=0.85 SGL_DETERMINISTIC=1 CONC=128 CONV_THREADS=16
#        SQLRL_YAML (default: first of ckpt/sqlrl_{A,B,C}_s1234/sqlrl_config.yaml, ckpt/sqlrl_smoke/A/...)
#        LIMIT=N (debug: first N items per set)  ALLOW_BUSY_GPU=0  MIN_FREE_GB=25
#        SGL_LAUNCH (tests only: replaces "python -m sglang.launch_server", e.g. tests/fake_sglang_server.py)
#
# Per model: (a) torch_dist -> HF into $ARL_ROOT/evalkit/tmp/<NAME>_hf (dist2hf.py, CPU);
# (b) one private SGLang server (dp=2, tp=1 per engine as in training; deterministic inference as in
#     training) started with env tag ARL_EVAL_SGL_TAG=<unique>, stopped by tag (lib_arl.sh) -- never
#     pkill / ray stop;  (c) final_eval_run.py per set (generate_sql.generate + rewards.reward_sql,
#     greedy, slime's eval sampling params);  (d) trajectories.jsonl + (e) summary.json per set.
# Resumable: a (model,set) with summary.json is skipped; a model with all sets done is not converted /
# served at all; an interrupted set resumes from trajectories.jsonl.partial. Any exit stops our SGLang.
# Recommended:  bash $ARL_ROOT/scripts/env/run_job.sh -n final_eval -- bash $ARL_ROOT/evalkit/final_eval.sh ...
set -uo pipefail
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
KIT=${KIT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
SQLRL_DIR=${SQLRL_DIR:-$ARL_ROOT/sqlrl}
DATA=${DATA:-$ARL_ROOT/data/spider_clean}
BASE=${BASE:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
SLIME_DIR=${SLIME_DIR:-$ENV_ROOT/src/slime}
MEGATRON_DIR=${MEGATRON_DIR:-$ENV_ROOT/src/Megatron-LM}
SCRIPTS_DIR=${SCRIPTS_DIR:-$ARL_ROOT/scripts/env}
TMP=${EVAL_TMP:-$ARL_ROOT/evalkit/tmp}
SGL_PORT=${SGL_PORT:-30100}; SGL_DP=${SGL_DP:-2}; SGL_MEM=${SGL_MEM:-0.85}; SGL_DETERMINISTIC=${SGL_DETERMINISTIC:-1}
CONC=${CONC:-128}; CONV_THREADS=${CONV_THREADS:-16}; MIN_FREE_GB=${MIN_FREE_GB:-25}; ALLOW_BUSY_GPU=${ALLOW_BUSY_GPU:-0}
SEED=${SEED:-1234}; LIMIT=${LIMIT:-}

SETS=val,dev; WITH_TEST=0; OUT=$ARL_ROOT/eval/final; DRY=0; KEEP_HF=0; SPECS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sets) SETS=$2; shift 2 ;;
    --with-test) WITH_TEST=1; shift ;;
    --out) OUT=$2; shift 2 ;;
    --dry) DRY=1; shift ;;
    --keep-hf) KEEP_HF=1; shift ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *=*) SPECS+=("$1"); shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ ${#SPECS[@]} -gt 0 ] || { echo "no models given (NAME=PATH ...)" >&2; exit 2; }
[ "$WITH_TEST" = 1 ] && [[ ",$SETS," != *",test,"* ]] && SETS="$SETS,test"
if [[ ",$SETS," == *",test,"* ]] && [ "$WITH_TEST" != 1 ]; then echo "test requires --with-test" >&2; exit 2; fi
IFS=, read -r -a SET_LIST <<< "$SETS"

set_file() {
  case "$1" in
    val) echo "$DATA/val_nonempty.jsonl" ;; dev) echo "$DATA/dev.jsonl" ;; test) echo "$DATA/test.jsonl" ;;
    *) return 1 ;;
  esac
}
for s in "${SET_LIST[@]}"; do set_file "$s" >/dev/null || { echo "unknown set: $s" >&2; exit 2; }; done

if [ -z "${SQLRL_YAML:-}" ]; then
  for c in $ARL_ROOT/ckpt/sqlrl_A_s1234 $ARL_ROOT/ckpt/sqlrl_B_s1234 $ARL_ROOT/ckpt/sqlrl_C_s1234 $ARL_ROOT/ckpt/sqlrl_smoke/A; do
    [ -f "$c/sqlrl_config.yaml" ] && { SQLRL_YAML=$c/sqlrl_config.yaml; break; }
  done
fi
SQLRL_YAML=${SQLRL_YAML:-}

# shellcheck disable=SC1091
source "$SCRIPTS_DIR/lib_arl.sh"
log() { arl_log "final_eval: $*"; }
q() { printf '%q ' "$@"; }
CHILD=""
# children run in the background + wait, so that a TERM to this script runs the trap at once (bash defers
# traps while a foreground child runs); on_exit then stops the child and our SGLang.
run() {
  if [ "$DRY" = 1 ]; then echo "  [dry] $(q "$@")"; return 0; fi
  "$@" & CHILD=$!
  wait "$CHILD"; local rc=$?
  CHILD=""
  return $rc
}

model_kind() {  # hf | dist | ''
  if [ -f "$1/config.json" ]; then echo hf
  elif [ -f "$1/.metadata" ] || ls "$1"/*.distcp >/dev/null 2>&1; then echo dist
  elif [ "$DRY" = 1 ] && [[ "$(basename "$1")" == iter_* ]]; then echo dist   # dry run before training ends
  else echo ""; fi
}

SGL_TAG=""; SGL_PID=""
stop_sglang() {
  [ -n "$SGL_TAG" ] || return 0
  log "stopping SGLang tag=$SGL_TAG"
  arl_terminate_tagged "" "ARL_EVAL_SGL_TAG=$SGL_TAG" 40
  SGL_TAG=""; SGL_PID=""
}
on_exit() {
  local rc=$?
  if [ -n "$CHILD" ] && arl_pid_alive "$CHILD"; then
    log "stopping child $CHILD"; kill -TERM "$CHILD" 2>/dev/null
    for _ in $(seq 1 20); do arl_pid_alive "$CHILD" || break; sleep 0.5; done
    arl_pid_alive "$CHILD" && kill -KILL "$CHILD" 2>/dev/null
  fi
  stop_sglang
  [ "$DRY" = 1 ] || echo "$( [ $rc = 0 ] && echo completed || echo failed:$rc ) $(date -Is)" > "$ARL_ROOT/state/eval/final_eval.status"
  exit $rc
}
trap on_exit EXIT
trap 'exit 130' INT TERM HUP

gpu_busy_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1; }

start_sglang() {  # $1 = HF dir, $2 = log
  SGL_TAG="evsgl-$(date +%m%d%H%M%S)-$$"
  local launcher
  read -r -a launcher <<< "${SGL_LAUNCH:-python -m sglang.launch_server}"   # SGL_LAUNCH: CPU test stand-in only
  local args=("${launcher[@]}" --model-path "$1" --host 127.0.0.1 --port "$SGL_PORT"
              --dp-size "$SGL_DP" --mem-fraction-static "$SGL_MEM" --log-level warning)
  [ "$SGL_DETERMINISTIC" = 1 ] && args+=(--enable-deterministic-inference)
  if [ "$DRY" = 1 ]; then echo "  [dry] ARL_EVAL_SGL_TAG=<tag> setsid $(q "${args[@]}") > $2 2>&1 &"; SGL_TAG=""; return 0; fi
  ARL_EVAL_SGL_TAG=$SGL_TAG setsid "${args[@]}" > "$2" 2>&1 < /dev/null &
  SGL_PID=$!
  local t0; t0=$(date +%s)
  while :; do
    if curl -s -m 5 "http://127.0.0.1:$SGL_PORT/health_generate" >/dev/null 2>&1 && \
       curl -s -m 5 "http://127.0.0.1:$SGL_PORT/get_model_info" | grep -q model_path; then break; fi
    if ! arl_pid_alive "$SGL_PID"; then log "SGLang died during start (see $2)"; tail -20 "$2"; return 1; fi
    if [ $(( $(date +%s) - t0 )) -gt 900 ]; then log "SGLang not ready after 900 s"; return 1; fi
    sleep 5
  done
  SGL_START_S=$(( $(date +%s) - t0 ))
  log "SGLang ready in ${SGL_START_S}s pid=$SGL_PID tag=$SGL_TAG"
}

if [ "$DRY" != 1 ]; then
  # shellcheck disable=SC1091
  source "$ENV_ROOT/activate.sh"
  mkdir -p "$OUT" "$TMP" "$ARL_ROOT/state/eval"
  echo "running pid=$$ $(date -Is)" > "$ARL_ROOT/state/eval/final_eval.status"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="127.0.0.1,localhost" NO_PROXY="127.0.0.1,localhost" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SPIDER_EXEC_DIR=$ARL_ROOT/datakit SLIME_DIR
export PYTHONPATH="$KIT:$SQLRL_DIR:$SLIME_DIR:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"

log "models=${#SPECS[@]} sets=${SET_LIST[*]} out=$OUT yaml=$SQLRL_YAML dry=$DRY"
[ -n "$SQLRL_YAML" ] || { echo "no sqlrl_config.yaml found; set SQLRL_YAML" >&2; exit 2; }
for f in "$KIT/final_eval_run.py" "$KIT/dist2hf.py" "$SQLRL_DIR/generate_sql.py" "$BASE/config.json"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
for s in "${SET_LIST[@]}"; do f=$(set_file "$s"); [ -e "$f" ] || { echo "missing data: $f" >&2; exit 2; }; done

T_ALL=$(date +%s)
for spec in "${SPECS[@]}"; do
  NAME=${spec%%=*}; SRC=${spec#*=}
  [[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad model name: $NAME" >&2; exit 2; }
  KIND=$(model_kind "$SRC")
  [ -n "$KIND" ] || { echo "$NAME: $SRC is neither an HF dir nor a torch_dist dir" >&2; exit 2; }
  MD=$OUT/$NAME
  TODO=()
  for s in "${SET_LIST[@]}"; do [ -f "$MD/$s/summary.json" ] || TODO+=("$s"); done
  if [ ${#TODO[@]} -eq 0 ]; then log "$NAME: all sets done -> skip"; continue; fi
  log "== $NAME ($KIND $SRC): to do ${TODO[*]}"
  [ "$DRY" = 1 ] || mkdir -p "$MD"
  T_MODEL=$(date +%s); CONV_S=0
  if [ "$KIND" = dist ]; then
    HF=$TMP/${NAME}_hf
    if [ -f "$HF/.convert_ok" ]; then
      log "$NAME: reuse converted $HF"
    else
      if [ "$DRY" != 1 ]; then
        free_gb=$(df -BG --output=avail "$TMP" | tail -1 | tr -dc 0-9)
        [ "$free_gb" -ge "$MIN_FREE_GB" ] || { log "only ${free_gb}G free on data disk (< $MIN_FREE_GB)"; exit 4; }
        rm -rf "$HF"
      fi
      t=$(date +%s)
      run env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$CONV_THREADS python "$KIT/dist2hf.py" --input-dir "$SRC" \
          --output-dir "$HF" --origin-hf-dir "$BASE" --force
      rc=$?
      [ "$rc" = 0 ] || { log "$NAME: conversion failed rc=$rc"; exit 5; }
      run python "$KIT/check_convert.py" --converted "$HF" --base "$BASE" --expect-trained --out "$MD/convert_check.json"
      rc=$?
      [ "$rc" = 0 ] || { log "$NAME: converted model failed the name/shape check"; exit 5; }
      [ "$DRY" = 1 ] || touch "$HF/.convert_ok"
      CONV_S=$(( $(date +%s) - t ))
    fi
  else
    HF=$SRC
  fi
  if [ "$DRY" != 1 ] && [ "$ALLOW_BUSY_GPU" != 1 ]; then
    for _ in $(seq 1 30); do   # memory of the previous (just stopped) server can take a few seconds to free
      used=$(gpu_busy_mb); [ -z "$used" ] && used=0
      [ "$used" -lt 2000 ] && break
      sleep 5
    done
    [ "$used" -lt 2000 ] || { log "GPU already in use (${used} MiB) -- refusing (ALLOW_BUSY_GPU=1 to override)"; exit 6; }
  fi
  SGL_START_S=0
  start_sglang "$HF" "$MD/sglang.log" || exit 7
  for s in "${TODO[@]}"; do
    [ "$DRY" = 1 ] || mkdir -p "$MD/$s"
    t=$(date +%s)
    run python "$KIT/final_eval_run.py" --url "http://127.0.0.1:$SGL_PORT" --tokenizer "$BASE" \
        --data "$(set_file "$s")" --out "$MD/$s/trajectories.jsonl" --summary "$MD/$s/summary.json" \
        --sqlrl-yaml "$SQLRL_YAML" --model-name "$NAME" --set-name "$s" --seed "$SEED" \
        --deterministic "$SGL_DETERMINISTIC" --concurrency "$CONC" ${LIMIT:+--limit $LIMIT}
    rc=$?
    [ "$rc" = 0 ] || { log "$NAME/$s: eval failed rc=$rc (rerun resumes)"; exit 8; }
    [ "$DRY" = 1 ] || echo "{\"model\":\"$NAME\",\"set\":\"$s\",\"src\":\"$SRC\",\"kind\":\"$KIND\",\"eval_s\":$(( $(date +%s) - t )),\"time\":\"$(date -Is)\"}" >> "$OUT/index.jsonl"
  done
  stop_sglang
  if [ "$DRY" != 1 ]; then
    printf '{"model":"%s","src":"%s","kind":"%s","hf":"%s","convert_s":%s,"sglang_start_s":%s,"model_total_s":%s,"sqlrl_yaml":"%s","sqlrl_yaml_md5":"%s","finished":"%s"}\n' \
      "$NAME" "$SRC" "$KIND" "$HF" "$CONV_S" "$SGL_START_S" "$(( $(date +%s) - T_MODEL ))" "$SQLRL_YAML" \
      "$(md5sum "$SQLRL_YAML" | cut -c1-32)" "$(date -Is)" > "$MD/model.json"
  fi
  if [ "$KIND" = dist ] && [ "$KEEP_HF" != 1 ]; then run rm -rf "$HF"; fi
done
log "all done in $(( $(date +%s) - T_ALL ))s"
if [ "$DRY" != 1 ]; then
  python - "$OUT" <<'EOF'
import json, os, sys
root = sys.argv[1]
print(f"{'model':22s} {'set':5s} {'n':>5s} {'acc':>6s} {'acc_ne':>6s} {'strict':>6s} {'submit':>6s} {'turns':>5s} {'exec':>5s}")
for m in sorted(os.listdir(root)):
    for s in ("val", "dev", "test"):
        p = os.path.join(root, m, s, "summary.json")
        if os.path.exists(p):
            j = json.load(open(p)); a = j["all"]; ne = j["nonempty"]
            print(f"{m:22s} {s:5s} {a['n']:5d} {a['exec_acc']:6.4f} {ne['exec_acc']:6.4f} {a['exec_acc_strict'] if a['exec_acc_strict'] is not None else float('nan'):6.4f} {a['submit_rate']:6.4f} {a['avg_turns']:5.2f} {a['avg_exec']:5.2f}")
EOF
fi
