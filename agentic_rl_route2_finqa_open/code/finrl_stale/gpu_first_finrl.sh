#!/bin/bash
# gpu_first_finrl.sh -- DRAFT, NOT STARTED. The first GPU session of route 2, as one job:
#   bash $ARL_ROOT/scripts/env/run_job.sh -n finrl_gpu_first -- bash $R2/finrl/gpu_first_finrl.sh
# Print only (no GPU, nothing started; children run in their own DRY mode):  DRY=1 bash gpu_first_finrl.sh
#
# Stages (STAGES, in order; a stage with a .done marker is skipped, so re-running resumes; the first failure stops
# the job unless CONTINUE_ON_FAIL=1):
#   pre        preflight: GPUs, data, base HF + torch_dist, slime, algo dir (stepcredit/step_slime), nothing running
#   roll3      MODE=smoke_rollout K=3 on envdev (2 rollouts x 64 trajectories, sampling only, no training)
#   roll1      MODE=smoke_rollout K=1 on envdev (same)
#   train_sp   MODE=smoke_train ARM=SP K=3 (3 training steps, full pipeline incl. step credit + P2, saves no ckpt)
#   base_eval  posteval_finrl.sh with MODELS=base, dev tasks only (val_k3 val_k1), SKIP_TEST=1; the DONE results are
#              reused by the final evaluation (same OUT), the test split is not touched here
# After each stage a short check (python, CPU) appends key numbers to $JD/summary.txt; a check failure fails the stage.
#
# Env: STAGES="pre roll3 roll1 train_sp base_eval"  CONTINUE_ON_FAIL=0  DRY=0  SEED=1
#      ARL_ROOT=/root/autodl-tmp/arl  R2=$ARL_ROOT/r2  JD=$R2/state/jobs/gpu_first (markers, logs, summary)
# Never: pkill / ray stop; children stop only what they started (tagged).
set -u
DRY=${DRY:-0}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
R2=${R2:-$ARL_ROOT/r2}
FINRL_DIR=${FINRL_DIR:-"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"}
ALGO_DIR=${ALGO_DIR:-$R2/algo/sqlrl2}
DATA_DIR=${DATA_DIR:-$R2/data/finqa_open}
HF_CKPT=${HF_CKPT:-$ARL_ROOT/models/Qwen3-4B-Instruct-2507}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
SLIME_DIR=${SLIME_DIR:-$ENV_ROOT/src/slime}
JD=${JD:-$R2/state/jobs/gpu_first}
STAGES=${STAGES:-"pre roll3 roll1 train_sp base_eval"}
CONTINUE_ON_FAIL=${CONTINUE_ON_FAIL:-0}
SEED=${SEED:-1}
PY=${PY:-python3}
mkdir -p "$JD"
SUM=$JD/summary.txt
say() { echo "[gpu_first $(date '+%F %T')] $*" | tee -a "$JD/job.log"; }

run_name() { echo "finrl_$1_$2_k$3_s$SEED"; }   # = run_finrl.sh default RUN_NAME (MODE, ARM or CREDIT, K)

# ------------------------------------------------------------------ checks (CPU only)
check_rollout() {   # $1 = OUT_DIR; needs >=1 rollout line in metrics.jsonl; prints key numbers
  $PY - "$1" <<'EOF'
import json, sys
p = sys.argv[1] + "/metrics.jsonl"
rows = [json.loads(l) for l in open(p) if '"kind": "rollout"' in l]
if not rows:
    sys.exit("no rollout metrics in " + p)
keys = ["finrl/acc", "finrl/submitted", "finrl/n_calls", "finrl/excess_calls", "finrl/phi_final", "finrl/dup_rate",
        "finrl/invalid_rate", "finrl/truncated", "finrl/budget_exhausted", "finrl/tokens_p50", "finrl/tokens_p95",
        "finrl/tokens_max", "finrl/score", "finrl/cost", "finrl/rollout_time_s"]
for r in rows:
    print("  rollout %s: " % r["rollout_id"] + " ".join("%s=%.4g" % (k[6:], r[k]) for k in keys if k in r))
if max(r.get("finrl/tokens_max", 0) for r in rows) > 12288:
    print("  WARNING tokens_max > 12288")
EOF
}

check_train() {     # $1 = OUT_DIR; needs train/loss for every step in metrics_all.jsonl (exporter output)
  $PY - "$1" <<'EOF'
import json, sys
p = sys.argv[1] + "/metrics_all.jsonl"
rows = [json.loads(l) for l in open(p)]
tr = [r for r in rows if "train/loss" in r]
if len(tr) < 3:
    sys.exit("expected train/loss for 3 steps in %s, got %d" % (p, len(tr)))
keys = ["train/loss", "train/grad_norm", "train/pg_clipfrac", "train/ppo_kl", "perf/step_time", "perf/rollout_time",
        "perf/actor_train_time", "rollout/fin_acc", "rollout/fin_tokens_p95", "credit/max_abs_sum_err",
        "credit/adv_abs_mean", "credit/explained_variance", "credit/proc_sum_mean"]
for r in rows:
    print("  step %s: " % r["step"] + " ".join("%s=%.4g" % (k, r[k]) for k in keys if k in r))
bad = [r["step"] for r in rows if abs(r.get("credit/max_abs_sum_err", 0.0)) > 1e-6]
if bad:
    sys.exit("step credit sum check failed at steps %s" % bad)
EOF
}

check_eval() {      # base dev results
  local f
  for f in "$R2/eval/final/base/val_k3/rejudge.json" "$R2/eval/final/base/val_k1/rejudge.json"; do
    [ -f "$f" ] || { echo "missing $f"; return 1; }
    echo "  $f: $($PY -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:v for k,v in d.items() if k.startswith(("acc","n_"))})' "$f")"
  done
}

# ------------------------------------------------------------------ stages
stage_pre() {
  local ok=0 f
  for f in "$DATA_DIR/envdev_k3.jsonl" "$DATA_DIR/envdev_k1.jsonl" "$DATA_DIR/val_k3.jsonl" "$DATA_DIR/val_k1.jsonl" \
           "$DATA_DIR/pages.jsonl" "$HF_CKPT/config.json" "${HF_CKPT}_torch_dist" "$SLIME_DIR/train.py" \
           "$ALGO_DIR/stepcredit.py" "$ALGO_DIR/step_slime.py" "$FINRL_DIR/run_finrl.sh" "$FINRL_DIR/posteval_finrl.sh"; do
    if [ -e "$f" ]; then echo "  ok $f"; else echo "  MISSING $f"; ok=1; fi
  done
  if [ "$DRY" != 1 ]; then
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader \
      || { echo "  no nvidia-smi"; ok=1; }
    pgrep -af "sglang|ray::|train.py" | grep -v pgrep && { echo "  something GPU-related is already running"; ok=1; }
  fi
  return $ok
}

stage_roll() {      # $1 = K
  local name; name=$(run_name smoke_rollout traj "$1")
  env DRY="$DRY" MODE=smoke_rollout K="$1" SEED="$SEED" bash "$FINRL_DIR/run_finrl.sh" || return 1
  [ "$DRY" = 1 ] && return 0
  check_rollout "$R2/ckpt/$name"
}

stage_train_sp() {
  local name; name=$(run_name smoke_train SP 3)
  env DRY="$DRY" MODE=smoke_train ARM=SP K=3 SEED="$SEED" bash "$FINRL_DIR/run_finrl.sh" || return 1
  [ "$DRY" = 1 ] && return 0
  check_rollout "$R2/ckpt/$name" && check_train "$R2/ckpt/$name"
}

stage_base_eval() {
  env DRY="$DRY" MODELS="base=$HF_CKPT" TASKS_DEV="val_k3 val_k1" TASKS_TEST="" SKIP_TEST=1 STD="$R2/state/posteval_basedev" \
    bash "$FINRL_DIR/posteval_finrl.sh" || return 1
  [ "$DRY" = 1 ] && return 0
  check_eval
}

say "start stages: $STAGES (DRY=$DRY)"
rc_all=0
for s in $STAGES; do
  if [ -f "$JD/$s.done" ] && [ "$DRY" != 1 ]; then say "skip $s (done $(cat "$JD/$s.done"))"; continue; fi
  say "stage $s ..."
  t0=$(date +%s)
  case $s in
    pre) stage_pre ;;
    roll3) stage_roll 3 ;;
    roll1) stage_roll 1 ;;
    train_sp) stage_train_sp ;;
    base_eval) stage_base_eval ;;
    *) echo "unknown stage $s"; false ;;
  esac > "$JD/$s.log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  { echo "== $s rc=$rc ${dt}s"; grep -E '^  ' "$JD/$s.log" | tail -n 40; } >> "$SUM"
  if [ "$rc" = 0 ]; then
    [ "$DRY" = 1 ] || date -Is > "$JD/$s.done"
    say "stage $s ok (${dt}s)"
  else
    say "stage $s FAILED rc=$rc (${dt}s), log $JD/$s.log"
    rc_all=1
    [ "$CONTINUE_ON_FAIL" = 1 ] || break
  fi
done
say "end rc=$rc_all; summary $SUM"
exit $rc_all
