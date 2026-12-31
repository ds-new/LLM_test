#!/bin/bash
# posteval_finrl.sh -- FinQA-Open evaluation chain (counterpart of v2 posteval_v2.sh). DRAFT; one job:
#   bash $ARL_ROOT/scripts/env/run_job.sh -n posteval_finrl -- env MODELS="..." ARMS="..." bash posteval_finrl.sh
# Dry run (no GPU, no waiting; prints every command and checks inputs):  DRY=1 MODELS=... bash posteval_finrl.sh
#
# 0 wait (WAIT_RUNS): until every listed training run's status file ($R2/state/train/<run>.status) says completed or
#   failed, then until the GPUs are free. Nothing touches the GPU before that.
# 1 per model (one SGLang server per model and phase): slime dist checkpoint -> HF (v2 dist2hf.py + check_convert.py,
#   CPU), serve with SGLang (deterministic inference, tagged; stopped by tag only), evaluate every task with
#   fin_eval.py (greedy, per-item isolation, one retry, exit 3 -> one server restart), rejudge in the background
#   (fin_eval_rejudge.py: strict + rounded), DONE marker per task. Model order as in MODELS.
# 2 dev tasks (TASKS_DEV) for all models; 3 test tasks (TASKS_TEST) only once, after ALL dev tasks are DONE
#   (TEST_LOCK noclobber, TEST_STARTED per task, TEST_DONE at the end; a started-unfinished test task is refused
#   unless TEST_RESUME_INCOMPLETE=1).  4 summary: fin_eval_summarize.py (plan from ARMS / COMPARE / BASE).
# Resume: start the same command again; DONE tasks are skipped, an interrupted task resumes from rows.jsonl.partial.
#
# Env:
#   MODELS   "name=path ..."  path = HF dir (config.json) | slime dist iter dir (.metadata) | run dir with
#            dist/latest_checkpointed_iteration.txt (final checkpoint is used). Example:
#            MODELS="base=$ARL_ROOT/models/Qwen3-4B-Instruct-2507 traj_s1=$R2/ckpt/finrl_train_traj_k3_s1"
#   ARMS     "arm=model,model ..." (seeds of one arm)   COMPARE "a:b ..."   BASE=base
#   TASKS_DEV="val_k3 val_k1"  TASKS_TEST="test_k3 test_k1"  (task name = data file stem in DATA_DIR)
#   WAIT_RUNS="finrl_train_traj_k3_s1 ..." (empty = no waiting)   SKIP_TEST=0  (TASKS_TEST="" = no test tasks at all)  TEST_RESUME_INCOMPLETE=0
#   OUT=$R2/eval/final  DATA_DIR=$R2/data/finqa_open  CONC=64  SGL_PORT=30010  SGL_DP=2  SGL_MEM=0.85  MIN_FREE_GB=25
#   LIMIT= (debug only; refused together with test)
#   v1.1: R_WRONG=0.0 SUBMIT_STRICT=0|1 RECOVER=0|N OVERLONG_SCALE=0|s OVERLONG_START=384 OVERLONG_END=0 -> fin_eval --recover / --overlong-*
#         (default OUT becomes $R2/eval/final_v11 so v1.0 DONE results are never mixed in)
# Never: pkill / ray stop / killing untagged processes; writes only under $OUT and $R2/state/posteval.
set -u
DRY=${DRY:-0}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
R2=${R2:-$ARL_ROOT/r2}
FINRL_DIR=${FINRL_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
V2PE=${V2PE:-$ARL_ROOT/v2/scripts/posteval}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
SLIME_DIR=${SLIME_DIR:-$ENV_ROOT/src/slime}
MEGATRON_DIR=${MEGATRON_DIR:-$ENV_ROOT/src/Megatron-LM}
LIB=${LIB:-$ARL_ROOT/scripts/env/lib_arl.sh}
RECOVER=${RECOVER:-0}; OVERLONG_SCALE=${OVERLONG_SCALE:-0}; OVERLONG_START=${OVERLONG_START:-384}; OVERLONG_END=${OVERLONG_END:-0}
V11_EVAL=()   # v1.1 switches for fin_eval (DESIGN section 13); results go to a separate default OUT (final_v11)
R_WRONG=${R_WRONG:-0.0}; SUBMIT_STRICT=${SUBMIT_STRICT:-0}
[ "$RECOVER" != 0 ] && V11_EVAL+=(--recover "$RECOVER")
[ "$R_WRONG" != 0.0 ] && [ "$R_WRONG" != 0 ] && V11_EVAL+=(--r-wrong "$R_WRONG")
[ "$SUBMIT_STRICT" != 0 ] && V11_EVAL+=(--submit-strict "$SUBMIT_STRICT")
[ "$OVERLONG_SCALE" != 0 ] && V11_EVAL+=(--overlong-scale "$OVERLONG_SCALE" --overlong-start "$OVERLONG_START" --overlong-end "$OVERLONG_END")
if [ ${#V11_EVAL[@]} -gt 0 ]; then OUT=${OUT:-$R2/eval/final_v11}; else OUT=${OUT:-$R2/eval/final}; fi
DATA_DIR=${DATA_DIR:-$R2/data/finqa_open}
STD=${STD:-$R2/state/posteval}
STATUS=$STD/status.txt
TMPHF=$OUT/_tmp_hf
BASE_HF=${BASE_HF:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
MODELS=${MODELS:-"base=$BASE_HF"}
ARMS=${ARMS:-}; COMPARE=${COMPARE:-}; BASE=${BASE:-base}
TASKS_DEV=${TASKS_DEV:-"val_k3 val_k1"}; TASKS_TEST=${TASKS_TEST-"test_k3 test_k1"}
WAIT_RUNS=${WAIT_RUNS:-}; SKIP_TEST=${SKIP_TEST:-0}; TEST_RESUME_INCOMPLETE=${TEST_RESUME_INCOMPLETE:-0}
CONC=${CONC:-64}; SGL_PORT=${SGL_PORT:-30010}; SGL_DP=${SGL_DP:-2}; SGL_MEM=${SGL_MEM:-0.85}; MIN_FREE_GB=${MIN_FREE_GB:-25}
CONV_THREADS=${CONV_THREADS:-1}
LIMIT=${LIMIT:-}
MAX_NEW=768; MAX_CTX=12288; BUDGET=14; BUDGET_X=10; PROMPT=minimal   # = training settings
SGL_ARGS=(--host 127.0.0.1 --port "$SGL_PORT" --dp-size "$SGL_DP" --mem-fraction-static "$SGL_MEM" --log-level warning
          --enable-deterministic-inference)
if [ -f "$LIB" ]; then
  # shellcheck disable=SC1090
  source "$LIB"
elif [ "$DRY" = 1 ]; then
  arl_pid_alive() { kill -0 "$1" 2>/dev/null; }
  arl_terminate_tagged() { :; }
else
  echo "missing $LIB" >&2; exit 2
fi

[ "$DRY" = 1 ] || mkdir -p "$OUT" "$STD" "$TMPHF" "$OUT/test"
st() { local line; line="[$(date '+%F %T')] $*"; if [ "$DRY" = 1 ]; then echo "  [status] $line"; else echo "$line" | tee -a "$STATUS"; fi; }
q() { printf '%q ' "$@"; }
CHILD=""
run() {
  if [ "$DRY" = 1 ]; then echo "  [dry] $(q "$@")"; return 0; fi
  "$@" & CHILD=$!
  wait "$CHILD"; local rc=$?; CHILD=""; return $rc
}

SGL_TAG=""; SGL_PID=""; CUR_MODEL=""; CUR_HF=""; HF_SERVED=""
stop_sglang() {
  [ -n "$SGL_TAG" ] || return 0
  st "SGLANG_STOP tag=$SGL_TAG model=$CUR_MODEL"
  arl_terminate_tagged "" "ARL_EVAL_SGL_TAG=$SGL_TAG" 40 >> "$STD/sglang_stop.log" 2>&1
  SGL_TAG=""; SGL_PID=""
}
gpu_used_max() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1; }
gpu_procs() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .; }
wait_gpu_free() {
  local i used n
  for ((i = 0; i < $1; i += 5)); do
    n=$(gpu_procs); used=$(gpu_used_max); [ -z "$used" ] && used=0
    [ "$n" = 0 ] && [ "$used" -lt 2000 ] && return 0
    sleep 5
  done
  return 1
}
on_exit() {
  local rc=$?
  if [ -n "$CHILD" ] && arl_pid_alive "$CHILD"; then kill -TERM "$CHILD" 2>/dev/null; sleep 2; arl_pid_alive "$CHILD" && kill -KILL "$CHILD" 2>/dev/null; fi
  stop_sglang
  if [ "$DRY" != 1 ]; then
    [ "$rc" != 0 ] && st "POSTEVAL_FAILED rc=$rc (resume: start the same command again)"
    [ -n "$CUR_HF" ] && [ -d "$CUR_HF" ] && case "$CUR_HF" in "$TMPHF"/*) rm -rf -- "$CUR_HF"; st "HF_TMP_DELETED $CUR_HF (exit)";; esac
  fi
  exit $rc
}
trap on_exit EXIT
trap 'exit 130' INT TERM HUP

if [ "$DRY" != 1 ] && [ -f "$ENV_ROOT/activate.sh" ]; then
  # shellcheck disable=SC1091
  source "$ENV_ROOT/activate.sh"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
[ "$DRY" = 1 ] && PY=python3

# ------------------------------------------------------------------ inputs
declare -A SRC
ORDER=()
for kv in $MODELS; do SRC[${kv%%=*}]=${kv#*=}; ORDER+=("${kv%%=*}"); done
resolve_src() {  # path -> HF dir | dist iter dir
  local p=$1 it
  if [ -f "$p/config.json" ] || [ -f "$p/.metadata" ]; then echo "$p"; return; fi
  if [ -f "$p/dist/latest_checkpointed_iteration.txt" ]; then
    it=$(cat "$p/dist/latest_checkpointed_iteration.txt"); printf '%s/dist/iter_%07d\n' "$p" "$it"; return; fi
  echo "$p"
}
model_kind() {
  if [ -f "$1/config.json" ]; then echo hf
  elif [ -f "$1/.metadata" ]; then echo dist
  elif [ "$DRY" = 1 ]; then echo pending
  else echo ""; fi
}
missing=0
for f in "$FINRL_DIR/fin_eval.py" "$FINRL_DIR/fin_eval_rejudge.py" "$FINRL_DIR/fin_eval_summarize.py" \
         "$DATA_DIR/pages.jsonl" "$BASE_HF/config.json"; do
  [ -e "$f" ] || { echo "MISSING input: $f"; missing=1; }
done
for t in $TASKS_DEV $TASKS_TEST; do
  f=$DATA_DIR/$t.jsonl; n=$(grep -c . "$f" 2>/dev/null); n=${n:-0}
  if [ "$n" = 0 ]; then echo "MISSING data $f"; missing=1; else [ "$DRY" = 1 ] && echo "  data ok: $t ($n sessions)"; fi
done
for m in "${ORDER[@]}"; do
  s=$(resolve_src "${SRC[$m]}"); k=$(model_kind "$s")
  [ "$DRY" = 1 ] && echo "  model $m -> $s ($k)"
  [ -n "$k" ] || { echo "MISSING model $m: ${SRC[$m]}"; missing=1; }
  if [ "$k" != hf ] && [ "$DRY" != 1 ]; then
    for f in "$V2PE/dist2hf.py" "$V2PE/check_convert.py" "$SLIME_DIR/tools/convert_torch_dist_to_hf.py"; do
      [ -e "$f" ] || { echo "MISSING converter: $f"; missing=1; }
    done
  fi
done
[ "$missing" = 0 ] || { echo "input check failed"; exit 2; }
if [ -n "$LIMIT" ] && [ -n "$TASKS_TEST" ] && [ "$SKIP_TEST" != 1 ]; then echo "LIMIT is for debugging; refusing with test"; exit 2; fi

# ------------------------------------------------------------------ 0 wait for training runs
run_state() { local f=$R2/state/train/$1.status; [ -f "$f" ] || { echo unknown; return; }; cut -d' ' -f1 "$f" | cut -d: -f1; }
if [ -n "$WAIT_RUNS" ]; then
  if [ "$DRY" = 1 ]; then for r in $WAIT_RUNS; do echo "  wait run $r: now '$(run_state "$r")' (waits for completed/failed)"; done
  else
    st "WAIT_RUNS start: $WAIT_RUNS"
    t0=$(date +%s); last=0
    while :; do
      busy=""; for r in $WAIT_RUNS; do case "$(run_state "$r")" in completed|failed) ;; *) busy="$busy $r";; esac; done
      [ -z "$busy" ] && break
      [ $(( $(date +%s) - last )) -ge 600 ] && { last=$(date +%s); st "WAIT_RUNS still running:$busy ($(( ($(date +%s) - t0) / 60 )) min)"; }
      sleep 60
    done
    st "WAIT_RUNS end: $(for r in $WAIT_RUNS; do printf '%s=%s ' "$r" "$(run_state "$r")"; done)"
    wait_gpu_free 1800 || { st "GPU not free 30 min after the runs ended"; exit 9; }
    st "GPU free"
  fi
fi

# ------------------------------------------------------------------ serving
start_sglang() {  # HF LOG
  SGL_TAG="fpe-$(date +%m%d%H%M%S)-$$"
  if [ "$DRY" = 1 ]; then echo "  [dry] ARL_EVAL_SGL_TAG=<tag> setsid $PY -m sglang.launch_server --model-path $1 ${SGL_ARGS[*]} > $2 2>&1 &"; SGL_TAG=""; return 0; fi
  ARL_EVAL_SGL_TAG=$SGL_TAG setsid $PY -m sglang.launch_server --model-path "$1" "${SGL_ARGS[@]}" > "$2" 2>&1 < /dev/null &
  SGL_PID=$!
  local t0; t0=$(date +%s)
  until curl -s -m 5 "http://127.0.0.1:$SGL_PORT/health_generate" >/dev/null 2>&1; do
    arl_pid_alive "$SGL_PID" || { st "SGLANG_DIED_AT_START $CUR_MODEL (see $2)"; SGL_TAG=""; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 900 ] && { st "SGLANG_NOT_READY_900S $CUR_MODEL"; return 1; }
    sleep 5
  done
  st "SGLANG_READY model=$CUR_MODEL $(( $(date +%s) - t0 ))s tag=$SGL_TAG"
}
serve() {  # NAME PHASE
  local NAME=$1 PH=$2 S K free_gb
  S=$(resolve_src "${SRC[$NAME]}"); K=$(model_kind "$S"); CUR_MODEL=$NAME
  [ "$DRY" = 1 ] || mkdir -p "$OUT/$NAME"
  if [ "$K" = hf ]; then HF_SERVED=$S
  else
    HF_SERVED=$TMPHF/${NAME}_hf; CUR_HF=$HF_SERVED
    if [ "$DRY" != 1 ]; then
      free_gb=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
      [ "$free_gb" -ge "$MIN_FREE_GB" ] || { st "DISK only ${free_gb}G free"; exit 4; }
      rm -rf -- "$HF_SERVED"
    fi
    run env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$CONV_THREADS" PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR" \
      nice -n 10 $PY "$V2PE/dist2hf.py" --input-dir "$S" --output-dir "$HF_SERVED" --origin-hf-dir "$BASE_HF" --force \
      || { st "CONVERT_FAILED $NAME"; exit 5; }
    run env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$CONV_THREADS" nice -n 10 $PY "$V2PE/check_convert.py" --converted "$HF_SERVED" \
      --base "$BASE_HF" --expect-trained --out "$OUT/$NAME/convert_check_$PH.json" || { st "CONVERT_CHECK_FAILED $NAME"; exit 5; }
    [ "$DRY" = 1 ] || st "CONVERTED $NAME $S -> $HF_SERVED"
  fi
  [ "$DRY" = 1 ] || wait_gpu_free 150 || { st "GPU busy before SGLang for $NAME"; exit 6; }
  start_sglang "$HF_SERVED" "$OUT/$NAME/sglang_$PH.log" || exit 7
}
unserve() {
  stop_sglang
  [ "$DRY" = 1 ] && { echo "  [dry] stop SGLang by tag; delete converted HF dir; wait for background rejudges"; CUR_HF=""; return; }
  wait_gpu_free 150 || st "WARNING GPU not free after stopping $CUR_MODEL"
  [ -n "$CUR_HF" ] && case "$CUR_HF" in "$TMPHF"/*) rm -rf -- "$CUR_HF"; st "HF_TMP_DELETED $CUR_HF";; esac
  CUR_HF=""
}

# ------------------------------------------------------------------ one evaluation
NEVAL=0; RJ_PIDS=""
eval_task() {  # MODEL TASK PHASE
  local M=$1 T=$2 PH=$3 D f rc args t
  D=$OUT/$M/$T; f=$DATA_DIR/$T.jsonl; NEVAL=$((NEVAL + 1))
  if [ "$DRY" != 1 ] && [ -e "$D/DONE" ]; then st "SKIP_DONE $M/$T"; return 0; fi
  if [ "$DRY" != 1 ] && [ "$PH" = test ] && [ -e "$D/TEST_STARTED" ] && [ "$TEST_RESUME_INCOMPLETE" != 1 ]; then
    st "TEST_REFUSED $M/$T started before ($(cat "$D/TEST_STARTED")) but not finished; TEST_RESUME_INCOMPLETE=1 to finish"; exit 11; fi
  [ "$DRY" = 1 ] || mkdir -p "$D"
  [ "$DRY" != 1 ] && [ "$PH" = test ] && [ ! -e "$D/TEST_STARTED" ] && date -Is > "$D/TEST_STARTED"
  args=(--base-url "http://127.0.0.1:$SGL_PORT" --data "$f" --pages "$DATA_DIR/pages.jsonl" --tokenizer "$BASE_HF"
        --prompt "$PROMPT" --temperature ${EVAL_TEMP:-0} --top-p 1.0 --seed ${EVAL_SEED:-0} --concurrency "$CONC" --max-new-tokens "$MAX_NEW"
        --max-context-tokens "$MAX_CTX" --budget "$BUDGET" --budget-per-extra-question "$BUDGET_X" --save-text
        --out "$D/rows.jsonl" --summary "$D/summary.json" ${V11_EVAL[@]+"${V11_EVAL[@]}"})
  [ -n "$LIMIT" ] && args+=(--limit "$LIMIT")
  if [ "$DRY" = 1 ]; then
    echo "  [dry] #$NEVAL phase=$PH model=$M task=$T"
    echo "  [dry]   $PY $FINRL_DIR/fin_eval.py $(q "${args[@]}") > $D/stdout.log"
    echo "  [dry]   ($PY $FINRL_DIR/fin_eval_rejudge.py --rows $D/rows.jsonl --data $f --out $D/rejudge.jsonl --summary $D/rejudge.json && touch $D/DONE) &"
    return 0
  fi
  printf '{"model":"%s","task":"%s","phase":"%s","served_dir":"%s","args":"%s","start":"%s"}\n' \
    "$M" "$T" "$PH" "$HF_SERVED" "${args[*]}" "$(date -Is)" > "$D/meta.json"
  t=$(date +%s)
  run $PY "$FINRL_DIR/fin_eval.py" "${args[@]}" >> "$D/stdout.log" 2>&1; rc=$?
  if [ "$rc" = 3 ]; then
    st "SERVER_UNHEALTHY $M/$T -> restart SGLang once"
    stop_sglang; CUR_MODEL=$M; wait_gpu_free 150
    start_sglang "$HF_SERVED" "$OUT/$M/sglang_${PH}_restart.log" || exit 7
    run $PY "$FINRL_DIR/fin_eval.py" "${args[@]}" >> "$D/stdout.log" 2>&1; rc=$?
  fi
  [ "$rc" = 0 ] || { st "EVAL_FAILED $M/$T rc=$rc (see $D/stdout.log)"; exit 8; }
  st "EVAL $PH $M/$T secs=$(( $(date +%s) - t )) $(tail -1 "$D/stdout.log" | cut -c1-200)"
  ( nice -n 5 $PY "$FINRL_DIR/fin_eval_rejudge.py" --rows "$D/rows.jsonl" --data "$f" --out "$D/rejudge.jsonl" \
      --summary "$D/rejudge.json" > "$D/rejudge.log" 2>&1 && date -Is > "$D/DONE" \
      && st "REJUDGE $M/$T $(tail -1 "$D/rejudge.log" | cut -c1-200)" || st "REJUDGE_FAILED $M/$T" ) &
  RJ_PIDS="$RJ_PIDS $!"
}
wait_rejudges() { [ "$DRY" = 1 ] && return 0; local p; for p in $RJ_PIDS; do wait "$p" 2>/dev/null; done; RJ_PIDS=""; }
all_done() { local m=$1 t; shift; [ "$DRY" = 1 ] && return 1; for t in "$@"; do [ -e "$OUT/$m/$t/DONE" ] || return 1; done; return 0; }
run_model_phase() {  # MODEL PHASE TASK...
  local M=$1 PH=$2 T; shift 2
  [ $# -gt 0 ] || return 0
  if all_done "$M" "$@"; then st "SKIP_MODEL $PH $M"; return 0; fi
  echo "== [$PH] $M: $# evaluations"
  serve "$M" "$PH"
  for T in "$@"; do eval_task "$M" "$T" "$PH"; done
  unserve
  wait_rejudges
}

T_ALL=$(date +%s)
st "POSTEVAL_START dry=$DRY models='${ORDER[*]}' dev='$TASKS_DEV' test='$TASKS_TEST' conc=$CONC sglang='${SGL_ARGS[*]}'"
for M in "${ORDER[@]}"; do run_model_phase "$M" dev $TASKS_DEV; done
[ "$DRY" = 1 ] || st "DEV_PHASE_DONE ($(( ($(date +%s) - T_ALL) / 60 )) min)"

if [ -n "$TASKS_TEST" ] && [ "$SKIP_TEST" != 1 ]; then
  if [ "$DRY" != 1 ]; then
    for M in "${ORDER[@]}"; do for t in $TASKS_DEV; do [ -e "$OUT/$M/$t/DONE" ] || { st "TEST_BLOCKED: dev not complete ($M/$t)"; exit 10; }; done; done
    if [ -e "$OUT/test/TEST_DONE" ]; then st "TEST_ALREADY_DONE -> not evaluated again"
    elif ( set -C; echo "test started $(date -Is) models='${ORDER[*]}'" > "$OUT/test/TEST_LOCK" ) 2>/dev/null; then st "TEST_LOCK created"
    else st "TEST_LOCK exists: continuing unfinished test tasks only"; fi
  else
    echo "  [dry] TEST_LOCK (noclobber) + TEST_STARTED per task + TEST_DONE at the end"
  fi
  if [ "$DRY" = 1 ] || [ ! -e "$OUT/test/TEST_DONE" ]; then
    for M in "${ORDER[@]}"; do run_model_phase "$M" test $TASKS_TEST; done
    [ "$DRY" = 1 ] || { date -Is > "$OUT/test/TEST_DONE"; st "TEST_PHASE_DONE"; }
  fi
fi

# ------------------------------------------------------------------ summary
PLAN=$OUT/summary/plan.json
mkplan() {
  $PY - "$ARMS" "$COMPARE" "$BASE" "$TASKS_DEV $TASKS_TEST" <<'EOF'
import json, sys
arms = {kv.split("=")[0]: kv.split("=")[1].split(",") for kv in sys.argv[1].split() if "=" in kv}
cmp = [c.split(":") for c in sys.argv[2].split() if ":" in c]
print(json.dumps({"arms": arms, "compare": cmp, "base": sys.argv[3] or None, "tasks": sys.argv[4].split()}))
EOF
}
if [ "$DRY" = 1 ]; then
  echo "  [dry] plan: $(mkplan)"
  echo "  [dry] $PY $FINRL_DIR/fin_eval_summarize.py --root $OUT --plan $PLAN --out-dir $OUT/summary"
  echo "== DRY: $NEVAL evaluations listed"
  exit 0
fi
mkdir -p "$OUT/summary"; mkplan > "$PLAN"
run $PY "$FINRL_DIR/fin_eval_summarize.py" --root "$OUT" --plan "$PLAN" --out-dir "$OUT/summary" > "$STD/summarize.log" 2>&1 \
  && st "SUMMARY written $OUT/summary/eval_summary.{json,md}" || st "SUMMARY_FAILED (see $STD/summarize.log)"
st "POSTEVAL_DONE total $(( ($(date +%s) - T_ALL) / 60 )) min; evaluations=$NEVAL"
exit 0
