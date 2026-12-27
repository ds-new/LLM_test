#!/usr/bin/env bash
# Short run of a training config on the GPUs it will use: evaluation, diagnostics and checkpoint every
# SMOKE_EVERY steps for SMOKE_STEPS steps, then lm05b.tools.check_smoke validates the run. The run directory is
# deleted afterwards (KEEP_SMOKE=1 keeps it). On 2026-12-25 two bugs showed only on GPU (the diagnostics in fp32
# under FlashAttention-2, an fla autotune config at 12 heads); a run like this one catches that class in minutes.
#   NGPU=2 bash scripts/smoke_test.sh configs/model/main_hybrid.yaml configs/train/a800x2_stage1.yaml configs/data/stage1_mix.yaml
# Exit status: 0 passed, 1 failed (the training run's own status is printed).
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=$1; TRAIN=$2; DATA=$3; shift 3
STEPS=${SMOKE_STEPS:-60}; EVERY=${SMOKE_EVERY:-20}
OUT=${SMOKE_OUT:-/root/autodl-tmp/runs}
NAME=smoke_$(basename "$MODEL" .yaml)_$(date +%Y%m%d_%H%M%S)
echo "[smoke] $NAME: $STEPS steps, eval / diagnostics / checkpoint every $EVERY"
MAX_RETRIES=0 AUTO_SHUTDOWN=0 bash scripts/run_train.sh "$MODEL" "$TRAIN" "$DATA" --set run_name="$NAME" \
  out_dir="$OUT" max_steps="$STEPS" eval_interval="$EVERY" diag_interval="$EVERY" ckpt_interval="$EVERY" \
  keep_last_ckpts=1 keep_every_ckpt=0 ckpt_keep_optim=1 eval_tokens_per_domain="${SMOKE_EVAL_TOKENS:-262144}" \
  wandb_mode=disabled "$@"
STATUS=$?
echo "[smoke] training exit status $STATUS"
python -m lm05b.tools.check_smoke --run_dir "$OUT/$NAME" --steps "$STEPS" --every "$EVERY" \
  --max_mem_gb "${SMOKE_MAX_MEM_GB:-75}" ${SMOKE_MIN_TOKPS:+--min_tokps "$SMOKE_MIN_TOKPS"}
CHECK=$?
if [ "${KEEP_SMOKE:-0}" != 1 ]; then rm -rf "${OUT:?}/$NAME"; fi
if [ "$STATUS" -ne 0 ] || [ "$CHECK" -ne 0 ]; then echo "[smoke] FAILED"; exit 1; fi
echo "[smoke] PASSED"
