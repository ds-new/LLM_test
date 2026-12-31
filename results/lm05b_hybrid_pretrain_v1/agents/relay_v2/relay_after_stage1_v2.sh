#!/bin/bash
# Relay v2 after stage 1 (12-28 16:00 decision; red-team items of redteam/rt_deliv_1415.md and rt_relay_v2_2050.md).
# Replaces relay/relay_after_stage1.sh, which stays as it was and must not be started. Design:
# relay_v2/anneal_ab_design_1820.md; item-by-item changes: relay_v2/CHANGES.md; simulated runs: relay_v2/TESTS.md.
#  0. start: AUTO_SHUTDOWN=0, inherited GPU/thread/retry variables cleared, lm05b_env.sh, TMPDIR on the data disk, locks;
#     preflight on a temporary copy of the code with patch v3.1 laid over it: CPU tests, the A_rep subset meta, the data
#     gate of every arm, config dry-runs against the newest stage-1 checkpoint, config comparison. The dedup selection
#     cache is built in the background.
#  1. wait for the stage-1 launcher found at start (PID and start time; none found: straight on); re-read relay.env;
#     end checks (step_00022889 complete with KEEP and optim.pt, '[run] exit status 0', GPUs idle, 2 GPUs)
#  2. deploy patch v3.1 (two-phase, gated), R12 docs, install the A/B configs, the same preflight on the deployed code
#  3. score step_00022889 with the arms' command (I1), then arms A, B, A_rep, 400 steps each from step_00022889, each
#     scored on the English dedup subset as soon as it ends; right after arm A, its drop on the 32 clean documents
#     against step_00022889 goes to relay_status.json (warnings.A_drop_below_1pct when below 1.0%: tell the user)
#     (a failed B or A_rep is skipped; a failed A means rule 3)
#  4. ab_decide_v2.py: A or B, never A_rep; stop for a human if arm A finished without a valid result
#  5. the full anneal, 5,723 steps from step_00022889, with the chosen mix; 6. average the registered checkpoints
#     27500, 28000, 28500, 28612 (stop for a human if one is missing)
# Nothing powers the machine off: AUTO_SHUTDOWN=0 is exported and passed to every run_train.sh. Any other failure stops
# the relay at that step; relay_status.json says where and why, and records every setting, selection, gate and result.
# Start once, after its red-team review, from any shell:
#   cd /root/autodl-tmp/lm05b_agents/relay_v2 && setsid nohup bash relay_after_stage1_v2.sh > relay.log 2>&1 < /dev/null &
# Stop it: kill its bash process (a running arm or the anneal keeps going and checkpoints as usual). Started again, it
# reuses finished arms of the same mix and settings and stops on anything it cannot attribute to itself.
set -uo pipefail
export AUTO_SHUTDOWN=0                                                    # R1
unset CUDA_VISIBLE_DEVICES MAX_RETRIES LOG_DIR OMP_NUM_THREADS PYTORCH_CUDA_ALLOC_CONF   # M1: nothing from the starting shell
R=/root/autodl-tmp; AG=$R/lm05b_agents; A=$AG/relay_v2; C=$R/lm05b; P=$AG/patch_v31
ST=$A/relay_status.json
S1=$R/runs/a800x2_s1/ckpt/step_00022889
S1_DEDUP=$A/s1_22889_dedup.json                                           # I1: step_00022889, scored like the arms
SEL=$AG/dedup_en_sel_1820.npz                                             # eval_dedup_en.py selection cache
MODEL=configs/model/main_hybrid_acap.yaml
ARM_TRAIN=configs/train/a800x2_anneal_ab_v2.yaml
ANNEAL_TRAIN=configs/train/a800x2_anneal.yaml
AVG_STEPS="27500 28000 28500 28612"          # M7: the registered average, the last 4 checkpoints of the anneal's grid
SAVE_FRESH_S=180     # I2: a step_*.tmp written to in the last 3 min is a save in progress; an older one is a leftover
SIG_MIN_AGE_S=60     # I2: a worker gets SIGTERM once it is 60 s old (train.py installs its handler during start-up)
INSTALL="configs/data/anneal_ab_B.yaml configs/data/anneal_ab_Arep.yaml $ARM_TRAIN"
CODE_TESTS="tests/test_train_e2e.py tests/test_v31.py tests/test_v31_p5.py"   # P5: test_v31_p5.py from code_tests/
cd "$A" || exit 1

lib() { PYTHONDONTWRITEBYTECODE=1 python3 "$A/relay_lib.py" "$@"; }   # no __pycache__ left in relay_v2/
log() { echo "[relay_v2] $(date '+%F %T') $*"; }
st() { lib phase "$ST" "$1" "$2" > /dev/null 2>&1 || echo "[relay_v2] (state file not written)"; log "$1: $2"; }
rec() { lib set "$ST" "$@" > /dev/null 2>&1 || log "(could not record $1)"; }   # dotted key, then --json/--str/--kv/--file
fail() { st stopped "$1"; exit 1; }
proc_start() {  # start time of a live process (a zombie counts as gone: PID 1 may never reap an orphaned launcher)
  local s; s=$(cat "/proc/$1/stat" 2> /dev/null) || return 1; s=${s##*) }; set -- $s
  case $1 in Z|X|x) return 1 ;; esac
  echo "${20}"
}
gpu_free_wait() {  # what: wait up to GPU_FREE_WAIT_MIN minutes for idle GPUs and no training process (R2)
  local t=0 out
  while :; do
    out=$(lib busy --brief) && return 0
    [ "$t" -ge "$GPU_FREE_WAIT_MIN" ] && { BUSY_REASON=$out; return 1; }
    [ "$t" = 0 ] && log "$1: GPUs or training not idle, waiting up to ${GPU_FREE_WAIT_MIN} min: $out"
    sleep 60 9>&- 8>&-; t=$((t + 1))
  done
}

load_settings() {  # when: read relay.env, check it (R9 numbers as numbers), record it (R10), build SETS
  local when=$1 out
  PATCH= ZLOSS= QK_GAIN_WD= ARMS= MIN_FREE_GB= RUN_STOP_FREE_GB= STAGE1_LOG= VENV= ENV_SH= DEDUP_TIMEOUT_MIN= SELECT_TIMEOUT_MIN=
  GPU_FREE_WAIT_MIN= TEST_TIMEOUT_MIN= WAIT_POLL_S= REP_TARGET_PASSES= APPLY_R12=
  source "$A/relay.env" || { echo "cannot read relay.env"; return 1; }
  export AUTO_SHUTDOWN=0                                                  # R1, whatever relay.env says
  out=$(lib settings --state "$ST" --when "$when" PATCH="$PATCH" ZLOSS="$ZLOSS" QK_GAIN_WD="$QK_GAIN_WD" \
        ARMS="$ARMS" MIN_FREE_GB="$MIN_FREE_GB" RUN_STOP_FREE_GB="$RUN_STOP_FREE_GB" STAGE1_LOG="$STAGE1_LOG" VENV="$VENV" ENV_SH="$ENV_SH" \
        DEDUP_TIMEOUT_MIN="$DEDUP_TIMEOUT_MIN" SELECT_TIMEOUT_MIN="$SELECT_TIMEOUT_MIN" \
        GPU_FREE_WAIT_MIN="$GPU_FREE_WAIT_MIN" TEST_TIMEOUT_MIN="$TEST_TIMEOUT_MIN" WAIT_POLL_S="$WAIT_POLL_S" \
        REP_TARGET_PASSES="$REP_TARGET_PASSES" APPLY_R12="$APPLY_R12") || { echo "$out"; return 1; }
  mapfile -t SETS <<< "$out"
}

preflight() {  # tag (start|post), checkpoint for the dry-runs: a temporary copy of the code, never the code itself (R4)
  local tag=$1 src=$2 tmp t arm data js f
  tmp=$(mktemp -d "$TMPDIR/relay_v2_${tag}_XXXXXX") || { echo "mktemp failed"; return 1; }
  t=$tmp/lm05b
  (
    lib copy-code "$C" "$t" || { echo "copy of $C failed"; exit 1; }
    if [ "$tag" = start ]; then            # lay patch v3.1 over the copy (the real deploy waits for stage 1 to end)
      PYTHONDONTWRITEBYTECODE=1 python3 "$A/deploy_v31_gated.py" --code "$t" --patch "$P" --backup-dir "$tmp/orig" --no-gate \
        || { echo "patch v3.1 does not apply to a copy of the running code"; exit 1; }
    fi
    for f in $INSTALL; do install -m 644 -D "$A/$f" "$t/$f" || exit 1; done
    cp "$A"/code_tests/test_*.py "$t/tests/" || exit 1
  ) > "$A/pre_${tag}.log" 2>&1 || { echo "preparing the copy failed (pre_${tag}.log)"; rm -rf "${tmp:?}"; return 1; }
  (cd "$t" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 PYTHONPATH="$t" nice -n 19 timeout -k 60 "${TEST_TIMEOUT_MIN}m" \
     python -m pytest -q -p no:cacheprovider $CODE_TESTS) > "$A/pre_${tag}_pytest.log" 2>&1 \
    || { echo "CPU tests failed on the $tag copy (pre_${tag}_pytest.log)"; rm -rf "${tmp:?}"; return 1; }
  (cd "$A" && PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout -k 60 10m python -m pytest -q -p no:cacheprovider tests) \
    > "$A/pre_${tag}_relaytests.log" 2>&1 \
    || { echo "relay_v2 unit tests failed (pre_${tag}_relaytests.log)"; rm -rf "${tmp:?}"; return 1; }
  # D2: the A_rep subset meta in the slice's own directory (written at start, verified byte-equal after stage 1)
  js=$(lib rep-subset --src-dir "$R/data/tok/fineweb_edu_score4" --target-passes "$REP_TARGET_PASSES" $AREP_SIZE \
       $([ "$tag" = post ] && echo --check-only)) || { echo "$js"; rm -rf "${tmp:?}"; return 1; }
  rec "rep_subset.$tag" --json "$js"
  for arm in ${ARMS//,/ }; do              # the data gate of every arm
    data=$(lib data-of arm "$arm") || { echo "$data"; rm -rf "${tmp:?}"; return 1; }
    rm -f "$A/gate_${tag}_$arm.json"
    if [ "$arm" = A_rep ]; then            # a probe: its own budget, and it must actually repeat
      (cd "$t" && CUDA_VISIBLE_DEVICES= PYTHONPATH="$t" python -m lm05b.tools.check_data --data "$t/$data" --tokens "$ARM_TOKENS" \
         --max_epochs 2.0 --json "$A/gate_${tag}_$arm.json") >> "$A/gate_${tag}.log" 2>&1
      js=$(lib gate-json "$A/gate_${tag}_$arm.json" --probe-suffix meta_rep_sub.json --min-epochs 1.3)
    else                                   # A and B can become the full anneal: its 6B-token budget, as in v1
      (cd "$t" && CUDA_VISIBLE_DEVICES= PYTHONPATH="$t" python -m lm05b.tools.check_data --data "$t/$data" --train "$t/$ANNEAL_TRAIN" \
         --max_epochs 2.5 --json "$A/gate_${tag}_$arm.json") >> "$A/gate_${tag}.log" 2>&1
      js=$(lib gate-json "$A/gate_${tag}_$arm.json")
    fi
    [ $? = 0 ] || { echo "data gate failed for arm $arm: $js (gate_${tag}.log)"; rm -rf "${tmp:?}"; return 1; }
    rec "gates.$tag.$arm" --json "$js"
  done
  for f in "$ARM_TRAIN" "$ANNEAL_TRAIN"; do    # R4/R9: what train.py's start-up check will say, before any GPU time
    js=$(CUDA_VISIBLE_DEVICES= lib dryrun --code "$t" --model "$t/$MODEL" --train "$t/$f" --src "$src" --zloss "$ZLOSS" \
         --set "${SETS[@]}" run_name=dryrun 2> "$A/dryrun_${tag}.err") \
      || { echo "config dry-run of $f against $src: $js $(tail -c 300 "$A/dryrun_${tag}.err")"; rm -rf "${tmp:?}"; return 1; }
    rec "dryrun.$tag.$(basename "$f" .yaml)" --json "$js"
  done
  js=$(CUDA_VISIBLE_DEVICES= lib cfg-compare --code "$t" --arm-train "$t/$ARM_TRAIN" --anneal-train "$t/$ANNEAL_TRAIN" --s1 "$S1" \
       --data-a "$t/configs/data/anneal_mix.yaml" --data-b "$t/configs/data/anneal_ab_B.yaml" \
       --data-arep "$t/configs/data/anneal_ab_Arep.yaml" --data-stage1 "$t/configs/data/stage1_mix_en55.yaml" \
       --arms "$ARMS" 2> "$A/cfgcmp_${tag}.err") || { echo "config comparison: $js"; rm -rf "${tmp:?}"; return 1; }
  rec "cfg_compare.$tag" --json "$js"
  rm -rf "${tmp:?}"
}

signal_workers() {  # name, record, stop-training arguments: SIGTERM, and its output appended to the state (I2 b)
  local name=$1 sig=$2 out; shift 2
  out=$(lib stop-training --record "$sig" --quiet-if-none "$@")
  [ -n "$out" ] && lib append "$ST" "runs.$name.signals" --json "$out" --keep 100 > /dev/null 2>&1
  return 0
}

run_stage() {  # name, log, run dir, data config, train config, MAX_RETRIES ('' = run_train.sh's default), --set args
  # returns 0 finished, 1 failed (STAGE_WHY says why), 2 stopped safely because the data disk ran low, 3 the launch
  # changed something other than an allowed z-loss (M3: systemic, the relay stops)
  local name=$1 lg=$2 rd=$3 data=$4 train=$5 retries=$6 pid v=pending low=0 free n_read=0 n_skip=0 sig
  shift 6
  DISK_STOP=
  sig=$TMPDIR/relay_v2_signalled_$name.json; rm -f "$sig"          # (pid, start time) of every worker signalled
  gpu_free_wait "$name" || { STAGE_WHY="GPUs or training not idle for ${GPU_FREE_WAIT_MIN} min: $BUSY_REASON"; return 1; }
  (cd "$C" && exec env NGPU=2 AUTO_SHUTDOWN=0 ${retries:+MAX_RETRIES=$retries} bash scripts/run_train.sh "$MODEL" "$train" \
     "$data" --set "$@") > "$lg" 2>&1 < /dev/null 9>&- 8>&- &
  pid=$!
  rec "runs.$name" --kv pid="$pid" log="$lg" started="$(date '+%F %T')"
  while kill -0 "$pid" 2> /dev/null; do
    if [ "$v" = pending ]; then            # R9: the first config-check line of the launch must list nothing unexpected
      v=$(lib log-verdict "$lg" --zloss "$ZLOSS")
      if [ "${v%%:*}" = bad ]; then        # the line comes after train.py installed its handler: signal at once
        st "$name" "unexpected config change in $(basename "$lg") (${v#bad:}): SIGTERM to its lm05b.train workers"
        signal_workers "$name" "$sig"
      fi
    fi
    # I2 b: once the config watcher or the disk gate has fired, every new worker (a retry) gets SIGTERM when 60 s old
    if [ "${v%%:*}" = bad ] || [ -n "$DISK_STOP" ]; then signal_workers "$name" "$sig" --min-age "$SIG_MIN_AGE_S" --only-new; fi
    # red team 18:20 item 3: free space while the run lasts. I2 a: not while a checkpoint is being written (a step_*.tmp
    # changed in the last SAVE_FRESH_S s); a stale .tmp left by a failed save does not stop the readings. Two readings
    # in a row below RUN_STOP_FREE_GB -> SIGTERM: train.py saves after the step and stops (status 3, no retry); I2 b:
    # the gate stays armed and signals again after every two more low readings while workers exist. Nothing is deleted.
    if lib saving "$rd" --fresh-s "$SAVE_FRESH_S"; then
      n_skip=$((n_skip + 1))
    else
      n_read=$((n_read + 1))
      free=$(lib free-gb "$R")
      if [ -n "$free" ] && [ "$free" -lt "$RUN_STOP_FREE_GB" ]; then low=$((low + 1)); else low=0; fi
      if [ "$low" -ge 2 ]; then
        if [ -z "$DISK_STOP" ]; then
          DISK_STOP="$free GiB free"
          st "$name" "data disk below ${RUN_STOP_FREE_GB} GiB ($DISK_STOP): SIGTERM to its lm05b.train workers (checkpoint after this step, no retry); nothing is deleted"
        fi
        signal_workers "$name" "$sig" --min-age "$SIG_MIN_AGE_S"
        low=0
      fi
    fi
    sleep 10
  done
  wait "$pid"
  v=$(lib log-verdict "$lg" --zloss "$ZLOSS")    # every attempt's config check, after the fact
  rec "runs.$name.config_check" --str "$v"
  rec "runs.$name.ended" --str "$(date '+%F %T')"
  rec "runs.$name.disk_readings" --kv taken="$n_read" skipped_while_saving="$n_skip"
  if [ "${v%%:*}" = bad ]; then                  # M3: before the disk stop; such a run is never resumed
    STAGE_WHY="unexpected config change in a launch ($v): it is systemic (every arm and the anneal start the same way)"
    return 3
  fi
  if [ -n "$DISK_STOP" ]; then
    rec "runs.$name.disk_stop" --str "$DISK_STOP"
    STAGE_WHY="the data disk fell below ${RUN_STOP_FREE_GB} GiB ($DISK_STOP); the run was stopped safely (checkpoint saved, no retry, nothing deleted)"
    return 2
  fi
  [ "$v" = ok ] || { STAGE_WHY="config check of the launch: $v"; return 1; }
  grep -q '^\[run\] exit status 0' "$lg" || { STAGE_WHY="no '[run] exit status 0' in $(basename "$lg")"; return 1; }
  return 0
}

sel_wait() {  # the background selection build is over before the first score; M9: a failure is recorded, not hidden
  [ -n "$SEL_PID" ] || return 0
  wait "$SEL_PID"; SEL_RC=$?; SEL_PID=
  rec dedup_selection.rc --str "$SEL_RC"
  if [ "$SEL_RC" != 0 ]; then
    rec warnings.dedup_selection --str "selection build exit $SEL_RC (dedup_select.log): every dedup score fails (--require-cache), E falls back to val/en_web/bpb, the 32-document drop of arm A is unavailable"
    log "WARNING: the dedup selection build failed (exit $SEL_RC, dedup_select.log): the scores will fail and the decision falls back as registered"
  fi
}

score() {  # name, checkpoint, output: the same eval_dedup_en.py command for step_00022889 and every arm (R6, I1, M9)
  local name=$1 ck=$2 out=$3 rc why
  rm -f "$out" "$out.tmp"
  if ! gpu_free_wait "score $name"; then rec "scores.$name" --kv ok=no reason="GPUs not idle"; return 1; fi
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "${DEDUP_TIMEOUT_MIN}m" python "$AG/eval_dedup_en.py" --ckpt "$ck" --out "$out" \
    --cache "$SEL" --require-cache > "${out%.json}.log" 2>&1 < /dev/null 9>&- 8>&-
  rc=$?
  if [ "$rc" = 0 ] && [ -s "$out" ]; then rec "scores.$name" --kv ok=yes file="$(basename "$out")"; return 0; fi
  rm -f "$out"
  case $rc in 124) why=timeout ;; 3) why="no valid selection cache (--require-cache)" ;; *) why="see $(basename "${out%.json}.log")" ;; esac
  rec "scores.$name" --kv ok=no rc="$rc" reason="$why"
  log "dedup score of $name failed (rc $rc, $why): the decision falls back as registered"
  return 1
}

drop_check() {  # I1, 20:10 registration: arm A's drop on the 32 clean documents vs step_00022889, both from score()
  local line
  line=$(lib clean32-drop --s1 "$S1_DEDUP" --arm "$A/ab_A_dedup.json" --state "$ST" --why "${1:-}")
  log "$line"
}

# ============================================================================ 0. start
exec 9> "$A/relay.lock"
flock -n 9 || { echo "[relay_v2] another relay v2 holds relay_v2/relay.lock: not starting. Processes holding it:"
                lib lock-holders "$A/relay.lock" --exclude $$; exit 1; }    # M2
if [ -e "$AG/relay/relay.lock" ]; then         # holding the v1 lock also keeps the old relay from starting
  exec 8< "$AG/relay/relay.lock"
  flock -n 8 || fail "the v1 relay (relay/relay_after_stage1.sh) holds its lock: stop it first (holders: $(lib lock-holders "$AG/relay/relay.lock" --exclude $$ | tr '\n' ';'))"
fi
if [ "$(lib get "$ST" phase 2> /dev/null)" = '"done"' ]; then log "already done (relay_status.json): nothing to do"; exit 0; fi
load_settings start > "$A/settings.out" 2>&1 || fail "relay.env: $(cat "$A/settings.out")"
REP_PASSES0=$REP_TARGET_PASSES                 # M5: frozen at start (the A_rep subset meta is written once, now)
source "$ENV_SH" || fail "cannot source $ENV_SH"                          # R8
export AUTO_SHUTDOWN=0
[ "$(command -v python)" = "$VENV/bin/python" ] || fail "python is $(command -v python), not $VENV/bin/python"
export TMPDIR=$R/tmp; mkdir -p "$TMPDIR" || fail "cannot create $TMPDIR"   # R8: temporary files on the data disk
lib env-record "$ST" env > /dev/null 2>&1 || log "(could not record the environment)"    # M1: once, as the runs see it
IDLE_MARK=$AG/ARM_IDLE_SHUTDOWN    # R1: with this file the watchdog powers off after 30 min without an lm05b job
[ -e "$IDLE_MARK" ] && fail "agents/ARM_IDLE_SHUTDOWN exists: the watchdog would power the machine off 30 min after the relay ends or stops; that is not this relay's decision (remove the file or keep it, then start the relay)"
for f in "$AG/eval_dedup_en.py" "$P/tree/lm05b/train.py" "$A/ab_decide_v2.py" "$A/deploy_v31_gated.py" $INSTALL; do
  [ -f "$f" ] || [ -f "$A/$f" ] || fail "missing $f"
done
ARM_TOKENS=$(python3 -c 'import yaml,sys; t=yaml.safe_load(open(sys.argv[1])); print(int(t["max_steps"]) * int(t["global_batch_tokens"]))' \
  "$A/$ARM_TRAIN") || fail "cannot read $ARM_TRAIN"
ARM_FINAL=$(lib final-step --s1 "$S1" --train "$A/$ARM_TRAIN") || fail "cannot compute the arms' last step"
AREP_SIZE=$(python3 -c 'import yaml,sys; d=yaml.safe_load(open(sys.argv[1])); t=yaml.safe_load(open(sys.argv[2])); w=[float(s["weight"]) for s in d["sources"]]
print("--weight %r --steps %d --batch-tokens %d --seq-len %d" % (w[0] / sum(w), t["max_steps"], t["global_batch_tokens"], t["seq_len"]))' \
  "$A/configs/data/anneal_ab_Arep.yaml" "$A/$ARM_TRAIN") || fail "cannot size the A_rep subset"   # D2: from the configs
ANNEAL_FINAL=$(lib final-step --s1 "$S1" --train "$C/$ANNEAL_TRAIN") || fail "cannot compute the anneal's last step"
OUT=$(lib avg-ckpts --plan-only --run-dir "$R/runs/a800x2_anneal" --train "$C/$ANNEAL_TRAIN" --s1 "$S1" --steps $AVG_STEPS) \
  || fail "M7: $OUT"
rec relay --json "$(python3 -c 'import json,sys; print(json.dumps(dict(zip(sys.argv[1::2], sys.argv[2::2]))))' \
  pid $$ started "$(date '+%F %T')" python "$(command -v python)" TMPDIR "$TMPDIR" AUTO_SHUTDOWN "$AUTO_SHUTDOWN" \
  arm_tokens "$ARM_TOKENS" arm_final_step "$ARM_FINAL" anneal_final_step "$ANNEAL_FINAL" avg_steps "$AVG_STEPS")"
rec hashes --str "$(lib sha "$A/relay_after_stage1_v2.sh" "$A/relay_lib.py" "$A/ab_decide_v2.py" "$A/deploy_v31_gated.py" \
  "$AG/eval_dedup_en.py" "$A/relay.env" | tr '\n' ';')"
st started "patch $PATCH, z_loss $ZLOSS, qk_gain_wd $QK_GAIN_WD, arms $ARMS, --set ${SETS[*]}, AUTO_SHUTDOWN=0"
for f in $INSTALL; do                          # nothing of ours may already sit in the code with other content
  if [ -f "$C/$f" ] && ! cmp -s "$A/$f" "$C/$f"; then fail "$f already exists in the code with other content"; fi
done
SRC_NOW=$(lib newest-ckpt "$R/runs/a800x2_s1") || fail "no stage-1 checkpoint for the preflight dry-run"
st preflight "start: tests, A_rep subset, data gates, config dry-runs against $(basename "$SRC_NOW") (temporary copy)"
OUT=$(preflight start "$SRC_NOW") || fail "preflight (start): $OUT"
st preflight_ok "start: preflight passed"
SEL_PID=
IONICE=; ionice -c3 true 2> /dev/null && IONICE="ionice -c3"
( cd "$AG" && exec nice -n 19 $IONICE timeout -k 60 "${SELECT_TIMEOUT_MIN}m" python "$AG/eval_dedup_en.py" --select-only \
  --cache "$SEL" ) > "$A/dedup_select.log" 2>&1 < /dev/null 9>&- 8>&- &           # M2: it does not hold the locks
SEL_PID=$!
rec dedup_selection --kv pid="$SEL_PID" cache="$SEL" started="$(date '+%F %T')"

# ============================================================================ 1. stage 1 ends (R2, R10)
mapfile -t LAUNCH < <(lib procs --kind launcher)
if [ "${#LAUNCH[@]}" -eq 0 ] || [ -z "${LAUNCH[0]}" ]; then
  LAUNCH=()
  rec launcher --json '{"found_at_start": false}'
  st stage1_wait "no stage-1 launcher running at relay start: straight to the end checks"
else
  rec launcher --json "$(printf '%s\n' "${LAUNCH[@]}" | python3 -c 'import json,sys
print(json.dumps({"found_at_start": True, "procs": [dict(zip(("pid", "start", "cmd"), l.split(" ", 2))) for l in sys.stdin.read().splitlines()]}))')"
  while :; do
    alive=
    for l in "${LAUNCH[@]}"; do
      set -- $l
      [ "$(proc_start "$1")" = "$2" ] && alive="$alive $1"
    done
    [ -z "$alive" ] && break
    st waiting "stage 1 running (launcher pid$alive)"
    sleep "$WAIT_POLL_S" 9>&- 8>&-                # M2: a killed relay leaves nothing holding its lock
  done
  rec launcher.exited --str "$(date '+%F %T')"
fi
load_settings after_wait > "$A/settings.out" 2>&1 \
  || fail "relay.env after the wait: $(cat "$A/settings.out")"            # R10: the settings are frozen here
if [ "$REP_TARGET_PASSES" != "$REP_PASSES0" ]; then                       # M5
  rec warnings.rep_target_passes --str "REP_TARGET_PASSES changed during the wait ($REP_PASSES0 -> $REP_TARGET_PASSES): ignored, it is frozen at start"
  log "WARNING: REP_TARGET_PASSES changed during the wait ($REP_PASSES0 -> $REP_TARGET_PASSES): the start value is kept"
  REP_TARGET_PASSES=$REP_PASSES0
fi
rec settings_in_force --str after_wait
[ -e "$IDLE_MARK" ] && { rec warnings.idle_shutdown --str "ARM_IDLE_SHUTDOWN appeared during the wait"; log "WARNING: agents/ARM_IDLE_SHUTDOWN appeared during the wait: the watchdog powers off 30 min after the relay ends or stops (continuing: stopping now would trigger it)"; }
lib check-ckpt "$S1" 22889 --keep --optim > /dev/null || fail "no complete, KEEP-marked step_00022889 with optim.pt: $(lib check-ckpt "$S1" 22889 --keep --optim)"
grep -q '^\[run\] exit status 0' "$STAGE1_LOG" || fail "the stage-1 launcher log $STAGE1_LOG has no '[run] exit status 0'"
gpu_free_wait "end of stage 1" || fail "GPUs or training processes not idle after stage 1 for ${GPU_FREE_WAIT_MIN} min: $BUSY_REASON"
python -c 'import torch, sys; sys.exit(0 if torch.cuda.device_count() == 2 else 1)' || fail "2 GPUs not visible"
st stage1_done "step_00022889 complete and KEEP; launcher log exit status 0; GPUs idle"

# ============================================================================ 2. deploy and repeat the preflight
PYTHONDONTWRITEBYTECODE=1 python3 "$A/deploy_v31_gated.py" --code "$C" --patch "$P" > "$A/deploy.log" 2>&1
case $? in
  0) ;;
  3) fail "deploy_v31_gated.py: PARTIALLY deployed, the code is mixed (deploy.log): rerun relay_v2/deploy_v31_gated.py (or deploy_v31.sh), which completes it, then restart the relay" ;;
  *) fail "deploy_v31_gated.py refused, nothing changed (deploy.log)" ;;
esac
if [ "$APPLY_R12" = 1 ]; then
  python3 "$A/r12/apply_r12.py" --code "$C" > "$A/r12.log" 2>&1 || log "R12 residues not replaced (r12.log); continuing"
fi
for f in $INSTALL; do
  if [ -f "$C/$f" ] && ! cmp -s "$A/$f" "$C/$f"; then fail "$f exists in the code with other content"; fi
  install -m 644 -D "$A/$f" "$C/$f" || fail "cannot install $f"
done
st deployed "patch v3.1 deployed (deploy.log); A/B configs installed; repeating the preflight on the deployed code"
OUT=$(preflight post "$S1") || fail "preflight (after stage 1): $OUT"
st preflight_ok "post: tests, gates, dry-runs against step_00022889 and config comparison passed on the deployed code"

# ============================================================================ 3. step_00022889 and the arms (R3, R5, R11, I1)
AN=$R/runs/a800x2_anneal; KEEP_DECISION=0
OLD_CH=$(lib json-get "$ST" decision.choice 2> /dev/null); AN_CH=$(lib json-get "$ST" anneal.choice 2> /dev/null)
if [ -e "$AN" ] && [ -n "$OLD_CH" ] && [ "$OLD_CH" = "$AN_CH" ] && [ "$(lib json-get "$ST" decision.action 2> /dev/null)" = anneal ]; then
  KEEP_DECISION=1                        # M4: the anneal of a recorded decision has started: keep it, rescore nothing
  CH=$OLD_CH
  st decided "kept: the anneal with mix $CH has started (runs/a800x2_anneal), so its decision stands and no arm is rescored"
fi
if [ "$KEEP_DECISION" = 0 ]; then
  sel_wait
  st score "step_00022889: English dedup subset and the 32 clean documents, with the arms' command (I1)"
  score S1 "$S1" "$S1_DEDUP"
  A_FAILED=0
  for arm in ${ARMS//,/ }; do
    run=a800x2_ab_$arm; RD=$R/runs/$run; CK=$RD/ckpt/$(printf 'step_%08d' "$ARM_FINAL")
    rm -f "$A/ab_${arm}_dedup.json" "$A/ab_${arm}_dedup.json.tmp"         # R6: no score of an earlier run is read
    DATA=$(lib data-of arm "$arm") || fail "$DATA"
    if [ "$A_FAILED" = 1 ]; then
      rec "arms.$arm" --kv outcome=skipped reason="arm A did not finish: rule 3 decides A"; continue
    fi
    REUSED=0
    if [ -e "$RD" ]; then                  # R5: reuse only a finished arm of this mix and these settings
      why=$(lib run-state --kind arm --run-dir "$RD" --final-step "$ARM_FINAL" --data "$C/$DATA" --zloss "$ZLOSS" \
            --qkwd "$QK_GAIN_WD" --s1 "$S1" --log "$A/ab_$arm.log")
      case $? in
        0) REUSED=1 ;;
        3) [ "$(lib json-get "$ST" "arms.$arm.outcome" 2> /dev/null)" = disk_stopped ] \
             || fail "$RD exists and is not a finished arm $arm of this relay ($why): move it away, then restart the relay"
           case $(lib json-get "$ST" "runs.ab_$arm.config_check" 2> /dev/null) in
             bad:*) fail "$RD: its launch changed the config ($(lib json-get "$ST" "runs.ab_$arm.config_check")): not resumed (M3)" ;;
           esac
           st "ab_$arm" "resuming this relay's arm $arm, stopped earlier for disk space, from its checkpoint" ;;
        *) fail "$RD exists and is not a finished arm $arm of this relay ($why): move it away, then restart the relay" ;;
      esac
    fi
    if [ "$REUSED" = 1 ]; then
      rec "arms.$arm" --kv outcome=finished reused=yes; st "ab_$arm" "already finished ($RD): reused"
    else
      [ "$(lib free-gb "$R")" -ge "$MIN_FREE_GB" ] || fail "data disk below ${MIN_FREE_GB}G before arm $arm"
      st "ab_$arm" "running ($DATA)"
      STAGE_WHY=
      run_stage "ab_$arm" "$A/ab_$arm.log" "$RD" "$DATA" "$ARM_TRAIN" 1 run_name="$run" "${SETS[@]}"
      case $? in
        0) rm -f "$RD"/ckpt/step_*/optim.pt
           rec "arms.$arm" --kv outcome=finished ended="$(date '+%F %T')"
           st "ab_$arm" "finished" ;;
        2) rec "arms.$arm" --kv outcome=disk_stopped reason="$STAGE_WHY" ended="$(date '+%F %T')"
           fail "arm $arm: $STAGE_WHY. Free space (the relay deletes nothing), then restart the relay: it resumes arm $arm from its checkpoint" ;;
        3) rec "arms.$arm" --kv outcome=config_stopped reason="$STAGE_WHY" ended="$(date '+%F %T')"
           fail "arm $arm: $STAGE_WHY: stop for a human (M3); runs/$run is left as it is and is never resumed" ;;
        *) case $STAGE_WHY in GPUs*) fail "arm $arm not started: $STAGE_WHY" ;; esac
           rec "arms.$arm" --kv outcome=failed reason="$STAGE_WHY" ended="$(date '+%F %T')"
           st "ab_$arm" "FAILED ($STAGE_WHY): skipped as R3 says"
           [ "$arm" = A ] && { A_FAILED=1; drop_check "arm A did not finish"; }
           continue ;;
      esac
    fi
    st "ab_$arm" "scoring on the English dedup subset (the command used for step_00022889)"
    score "$arm" "$CK" "$A/ab_${arm}_dedup.json"                         # I1: each arm as soon as it ends
    [ "$arm" = A ] && drop_check
  done

  # ========================================================================== 4. decision (A or B; R7)
  rm -f "$A/ab_decision.json" "$A/ab_outcomes.json"
  lib outcomes "$ST" "$ARMS" > "$A/ab_outcomes.json" || fail "cannot write ab_outcomes.json"
  PYTHONDONTWRITEBYTECODE=1 python3 "$A/ab_decide_v2.py" --arms "$ARMS" --outcomes "$A/ab_outcomes.json" --runs "$R/runs" --dedup-dir "$A" \
    --final-step "$ARM_FINAL" --out "$A/ab_decision.json" > "$A/ab_decide.log" 2>&1 || fail "ab_decide_v2.py failed (ab_decide.log)"
  rec decision --file "$A/ab_decision.json"
  ACTION=$(lib json-get "$A/ab_decision.json" action)
  [ "$ACTION" = anneal ] || fail "decision: stop for a human: $(lib json-get "$A/ab_decision.json" flag)"
  CH=$(lib json-get "$A/ab_decision.json" choice)
fi
[ "$CH" != A_rep ] || fail "assertion: A_rep can never be the anneal mix"
DATA=$(lib data-of anneal "$CH") || fail "assertion: the anneal mix must be A or B, the decision gave '$CH' ($DATA)"
[ "$KEEP_DECISION" = 1 ] || st decided "arm $CH ($DATA): $(lib json-get "$A/ab_decision.json" reason); flags: $(lib json-get "$A/ab_decision.json" flags)"

# ============================================================================ 5. the full anneal
ANNEAL_DONE=0
if [ -e "$AN" ]; then                    # R5: never resume someone else's anneal instead of branching from 22889
  why=$(lib run-state --kind anneal --run-dir "$AN" --final-step "$ANNEAL_FINAL" --data "$C/$DATA" --zloss "$ZLOSS" \
        --qkwd "$QK_GAIN_WD" --s1 "$S1" --log "$A/anneal.log")
  case $? in
    0) ANNEAL_DONE=1; st anneal "already finished with mix $CH: reused" ;;
    3) [ "$(lib json-get "$ST" anneal.choice 2> /dev/null)" = "$CH" ] \
         || fail "runs/a800x2_anneal exists (unfinished) but was not started by this relay with mix $CH: move it away"
       case $(lib json-get "$ST" runs.anneal.config_check 2> /dev/null) in
         bad:*) fail "runs/a800x2_anneal: its launch changed the config ($(lib json-get "$ST" runs.anneal.config_check)): not resumed (M3); stop for a human" ;;
       esac
       st anneal "resuming this relay's unfinished anneal (mix $CH) from its newest checkpoint" ;;
    *) fail "runs/a800x2_anneal exists and is not this relay's anneal with mix $CH ($why): move it away, then restart" ;;
  esac
fi
if [ "$ANNEAL_DONE" = 0 ]; then
  [ "$(lib free-gb "$R")" -ge "$MIN_FREE_GB" ] || fail "data disk below ${MIN_FREE_GB}G before the anneal"
  rec anneal --json "$(python3 -c 'import json,sys; print(json.dumps({"choice": sys.argv[1], "data": sys.argv[2], "sets": sys.argv[3:]}))' "$CH" "$DATA" "${SETS[@]}")"
  st anneal "running ($DATA), $ANNEAL_FINAL is the last step"
  STAGE_WHY=
  run_stage anneal "$A/anneal.log" "$AN" "$DATA" "$ANNEAL_TRAIN" "" "${SETS[@]}"
  case $? in
    0) ;;
    2) fail "the anneal: $STAGE_WHY. Free space (the relay deletes nothing), then restart the relay: it resumes this anneal from its newest checkpoint" ;;
    3) fail "the anneal: $STAGE_WHY: stop for a human (M3); runs/a800x2_anneal is left as it is and is never resumed" ;;
    *) fail "the anneal did not finish ($STAGE_WHY; anneal.log; run_train.sh retried crashes from the newest checkpoint)" ;;
  esac
  rec anneal.ended --str "$(date '+%F %T')"
fi

# ============================================================================ 6. average the registered checkpoints (M7)
FREE=$(lib free-gb "$R")                 # red team 18:20 item 3: avg_last4 writes another 2.0 GiB
[ -n "$FREE" ] && [ "$FREE" -ge "$RUN_STOP_FREE_GB" ] \
  || fail "data disk has ${FREE:-?} GiB free (< ${RUN_STOP_FREE_GB}) before averaging: the anneal is finished in runs/a800x2_anneal; free space (the relay deletes nothing), then restart the relay to average"
CKS=$(lib avg-ckpts --run-dir "$AN" --train "$C/$ANNEAL_TRAIN" --s1 "$S1" --steps $AVG_STEPS) \
  || fail "stop for a human: the registered average needs the anneal checkpoints $AVG_STEPS: $CKS (M7: nothing else is averaged in their place; the anneal itself is finished in runs/a800x2_anneal)"
rec avg --kv steps="$AVG_STEPS" ckpts="$CKS" out="$AN/avg_last4"
(cd "$C" && python -m lm05b.tools.avg_ckpt --ckpts $CKS --out "$AN/avg_last4") > "$A/avg.log" 2>&1 \
  || fail "averaging failed (avg.log)"
st done "anneal with mix $CH finished; average of checkpoints $AVG_STEPS in runs/a800x2_anneal/avg_last4; export and evals wait for their own checks$([ -e "$IDLE_MARK" ] && echo "; WARNING: agents/ARM_IDLE_SHUTDOWN exists, the watchdog powers off in 30 min")"
