#!/bin/bash
# chain_sqlrl.sh -- D11: Text-to-SQL GRPO groups A -> B -> C, run serially on the machine.
# Self-contained on the machine (no cloud session needed). Start as ONE job:
#   bash /root/autodl-tmp/arl/scripts/env/run_job.sh -n sqlrl_chain -- bash /root/autodl-tmp/arl/state/train/chain_sqlrl.sh
# Dry run (prints the three train.py commands, saves them, diffs them; starts nothing):
#   CHAIN_DRY=1 bash chain_sqlrl.sh
#
# Per group: env GROUP=<G> + the shared D11 settings -> /root/autodl-tmp/arl/sqlrl/run_sql_rl.sh
#   * rc != 0 -> one automatic retry; run_sql_rl.sh resumes from the latest model-only checkpoint
#     (optimizer + RNG rebuilt; logged). Second failure -> CHAIN_FAILED, later groups are not run.
#   * after every attempt: kill leftover processes of THAT attempt only (ARL_RAY_TAG in environ,
#     or command line / open fds inside that attempt's Ray temp dir; catches the orphaned
#     DashboardAgent / RuntimeEnvAgent seen after smoke C), then wait until no GPU compute process.
#   * GPU memory sampled every 3 s into <OUT>/gpumem.log ("epoch mib_gpu0 mib_gpu1").
#   * status per group: state/train/chain/group_<G>.json ; chain: state/train/chain/chain_status.txt
#   * touch state/train/chain/CHAIN_STOP to stop the chain before the next group starts.
set -u
ARL=${ARL:-/root/autodl-tmp/arl}
SQ=$ARL/sqlrl
ENVS=$ARL/scripts/env
ST=$ARL/state/train/chain
CHAIN_GROUPS=${CHAIN_GROUPS:-"A B C"}
CHAIN_DRY=${CHAIN_DRY:-0}
mkdir -p "$ST"
# shellcheck disable=SC1091
source "$ENVS/lib_arl.sh"     # arl_log, arl_proc_has_env, arl_is_protected_pid, arl_ancestors, arl_pid_alive

clog() { echo "[$(date '+%F %T')] $*" | tee -a "$ST/chain_status.txt"; }

# ---------------------------------------------------------------- shared D11 settings (identical for A/B/C)
EVAL_CFG=$ST/eval_val_dev.yaml
cat > "$EVAL_CFG" <<EOF
eval:
  datasets:
    - name: val
      path: $ARL/data/spider_clean/val_nonempty.jsonl
    - name: dev
      path: $ARL/data/spider_clean/dev.jsonl
EOF
COMMON=(
  SEED=1234 NUM_ROLLOUT=150 ROLLOUT_BATCH=32 N_SAMPLES=8 LR=2e-6
  MAX_TOKENS_PER_GPU=12288 SAVE_INTERVAL=30 EVAL_INTERVAL=10
  "EXTRA_ARGS=--sglang-enable-deterministic-inference --eval-config $EVAL_CFG"
)

out_dir() { echo "$ARL/ckpt/sqlrl_${1}_s1234"; }

# ---------------------------------------------------------------- dry run
if [ "$CHAIN_DRY" = 1 ]; then
  for G in $CHAIN_GROUPS; do
    env "${COMMON[@]}" GROUP="$G" DRY=1 bash "$SQ/run_sql_rl.sh" > "$ST/dryrun_$G.txt" 2>&1
    echo "== $G rc=$? -> $ST/dryrun_$G.txt"
    grep '^python3 ' "$ST/dryrun_$G.txt" | tr ' ' '\n' > "$ST/dryrun_$G.args"
  done
  set -- $CHAIN_GROUPS
  for G in "${@:2}"; do
    echo "== diff of train.py args: $1 vs $G"; diff "$ST/dryrun_$1.args" "$ST/dryrun_$G.args"
    echo "== diff of hook yaml: $1 vs $G"; diff "$(out_dir "$1")/sqlrl_config.yaml" "$(out_dir "$G")/sqlrl_config.yaml"
  done
  exit 0
fi

# ---------------------------------------------------------------- helpers
gpu_sampler() {   # $1 = log file
  while :; do
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ')" >> "$1"
    sleep 3
  done
}

# pids belonging to one attempt: env tag, or cmdline / cwd / open fd inside its Ray temp dir
attempt_pids() {  # $1 = tag  $2 = ray tmp dir
  local tag=$1 rtmp=$2 pid me=$$ hit f
  ARL_PROTECTED_PIDS="$(arl_ancestors | tr '\n' ' ') $me $BASHPID"
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    [ "$(arl_stat_field "$pid" 2)" = "$BASHPID" ] && continue   # our own short-lived helpers (grep/tr/readlink)
    arl_is_protected_pid "$pid" && continue
    hit=0
    if arl_proc_has_env "$pid" "ARL_RAY_TAG=$tag"; then hit=1
    elif tr '\0' ' ' < "$d/cmdline" 2>/dev/null | grep -qF -- "$rtmp"; then hit=1
    elif case "$(readlink "$d/cwd" 2>/dev/null)" in "$rtmp"|"$rtmp"/*) true ;; *) false ;; esac; then hit=1
    else
      for f in "$d"/fd/*; do
        case "$(readlink "$f" 2>/dev/null)" in "$rtmp"/*) hit=1; break ;; esac
      done
    fi
    [ "$hit" = 1 ] && echo "$pid"
  done
}

cleanup_attempt() {  # $1 = tag  $2 = ray tmp dir
  local pids left p i
  pids=$(attempt_pids "$1" "$2" | sort -n | uniq)
  if [ -z "$pids" ]; then clog "cleanup: no leftover processes for tag=$1"; return 0; fi
  for p in $pids; do clog "cleanup: TERM $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120)"; kill -TERM "$p" 2>/dev/null; done
  for ((i = 0; i < 20; i++)); do
    left=""; for p in $pids; do arl_pid_alive "$p" && left="$left $p"; done
    [ -z "$left" ] && break; sleep 1
  done
  if [ -n "$left" ]; then clog "cleanup: KILL$left"; for p in $left; do kill -KILL "$p" 2>/dev/null; done; sleep 2; fi
  left=$(attempt_pids "$1" "$2" | tr '\n' ' ')
  [ -n "$left" ] && clog "cleanup: WARNING still present: $left"
  return 0
}

wait_gpu_free() {
  local i n
  for ((i = 0; i < 60; i++)); do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    [ "$n" = 0 ] && { clog "GPU free ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '))"; return 0; }
    sleep 3
  done
  clog "WARNING: GPU compute processes still present after 180 s: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  return 1
}

write_group_status() {  # G attempt rc t_start t_end log out resumed
  python3 - "$@" <<'PY'
import ast, json, re, sys, os
G, att, rc, t0, t1, log, out, resumed = sys.argv[1:9]
txt = open(log, errors="ignore").read() if os.path.exists(log) else ""
steps = [int(m) for m in re.findall(r"model\.py:\d+ - step (\d+):", txt)]
evals = []
for m in re.finditer(r"- eval (\d+): (\{.*?\})\n", txt):
    try:
        d = ast.literal_eval(m.group(2)); evals.append((int(m.group(1)), {k: v for k, v in d.items() if k in ("eval/val", "eval/dev")}))
    except Exception:
        pass
ck = os.path.join(out, "dist", "latest_checkpointed_iteration.txt")
st = {"group": G, "attempt": int(att), "rc": int(rc), "start_ts": int(t0), "end_ts": int(t1),
      "minutes": round((int(t1) - int(t0)) / 60, 1), "resumed_with_new_optimizer": resumed == "1",
      "last_step_logged": max(steps) if steps else None, "steps_logged_this_attempt": len(steps),
      "latest_checkpoint_iteration": open(ck).read().strip() if os.path.exists(ck) else None,
      "evals": evals, "log": log}
p = os.path.join(os.environ["ST"], f"group_{G}.json")
hist = []
if os.path.exists(p):
    try:
        hist = json.load(open(p)).get("attempts", [])
    except Exception:
        hist = []
hist = [h for h in hist if h.get("attempt") != st["attempt"]] + [st]
json.dump({"group": G, "attempts": hist, "final": st}, open(p, "w"), indent=1)
print(json.dumps({k: st[k] for k in ("group", "attempt", "rc", "minutes", "last_step_logged", "latest_checkpoint_iteration")}),
      "last eval:", evals[-1] if evals else None)
PY
}

run_group() {
  local G=$1 OUT att rc tag rtmp t0 t1 log sp resumed
  OUT=$(out_dir "$G"); mkdir -p "$OUT/trace"
  for att in 1 2; do
    resumed=0
    if [ "$att" = 2 ]; then
      resumed=1
      if [ -f "$OUT/dist/latest_checkpointed_iteration.txt" ]; then
        clog "group $G: RETRY (attempt 2) resuming from checkpoint iteration $(cat "$OUT/dist/latest_checkpointed_iteration.txt"); optimizer and RNG are REBUILT (model-only checkpoints)"
      else
        clog "group $G: RETRY (attempt 2) from scratch: no checkpoint was written in attempt 1"
      fi
    fi
    tag="arl-sq$G$att-$(date +%m%d%H%M%S)"
    rtmp="$ARL/ray/sq$G$att$(date +%H%M)"
    log="$OUT/train.attempt$att.log"
    gpu_sampler "$OUT/gpumem.log" & sp=$!
    t0=$(date +%s)
    clog "group $G attempt $att START tag=$tag ray_tmp=$rtmp log=$log"
    env "${COMMON[@]}" GROUP="$G" RUN_TAG="$tag" RAY_TMP="$rtmp" SQLRL_TRACE_DIR="$OUT/trace" \
      bash "$SQ/run_sql_rl.sh" > "$log" 2>&1 < /dev/null
    rc=$?
    t1=$(date +%s)
    kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
    clog "group $G attempt $att END rc=$rc after $(( (t1 - t0) / 60 )) min"
    cleanup_attempt "$tag" "$rtmp"
    wait_gpu_free
    ST="$ST" write_group_status "$G" "$att" "$rc" "$t0" "$t1" "$log" "$OUT" "$resumed" 2>&1 | tee -a "$ST/chain_status.txt"
    du -sh "$OUT/dist" 2>/dev/null | tee -a "$ST/chain_status.txt"
    df -h "$ARL" | tail -1 | tee -a "$ST/chain_status.txt"
    [ "$rc" = 0 ] && return 0
  done
  return "$rc"
}

# ---------------------------------------------------------------- main
rm -f "$ST/CHAIN_FAILED" "$ST/CHAIN_DONE"
clog "chain START groups='$CHAIN_GROUPS' pid=$$ job=${ARL_JOB_ID:-none} settings: ${COMMON[*]}"
for G in $CHAIN_GROUPS; do
  if [ -e "$ST/CHAIN_STOP" ]; then clog "CHAIN_STOP present; not starting group $G"; exit 3; fi
  run_group "$G"; rc=$?
  if [ "$rc" != 0 ]; then
    echo "group $G failed twice (rc=$rc) at $(date -Is); later groups not run" > "$ST/CHAIN_FAILED"
    clog "CHAIN_FAILED: group $G failed twice (rc=$rc)"
    exit 1
  fi
  clog "group $G DONE"
done
date -Is > "$ST/CHAIN_DONE"
clog "chain DONE"
exit 0
