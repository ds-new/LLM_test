#!/usr/bin/env bash
# Launch / auto-resume a training stage on all local GPUs. Uses the active python (python -m torch.distributed.run):
# a bare `torchrun` is the system script on AutoDL images and would start workers without the venv (no fla kernels).
#   NGPU=8 AUTO_SHUTDOWN=1 MAX_RETRIES=2 scripts/run_train.sh MODEL.yaml TRAIN.yaml DATA.yaml [--set k=v ...]
# How an attempt ended comes from the status file that lm05b.train writes ($LM05B_STATUS_FILE): finished -> 0,
# stopped by a signal (checkpoint saved) -> 3, refused by the start-up config check -> 4; no file = crash. (torchrun
# turns every worker failure into exit status 1, so status 3 never reached this script before 12-27.)
# Crashes are retried from the newest checkpoint; with AUTO_SHUTDOWN=1 the machine powers off when the stage
# finishes or when retries are exhausted (an unrecoverable failure), but not after a manual stop or a refused config
# (the machine stays up so the launch can be fixed).
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=$1; TRAIN=$2; DATA=$3; shift 3
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
MAX_RETRIES=${MAX_RETRIES:-2}
LOG_DIR=${LOG_DIR:-/root/autodl-tmp/logs}
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # less fragmentation at mb 8 (same speed in the bench)
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true   # one memmap per shard
export LM05B_STATUS_FILE="$LOG_DIR/run_status_$$.txt"
attempt=0
while true; do
  LOG="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S)_$$.log"
  echo "[run] attempt $attempt on $NGPU GPU(s), log $LOG"
  rm -f "$LM05B_STATUS_FILE"
  python -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m lm05b.train --model "$MODEL" --train "$TRAIN" --data "$DATA" "$@" 2>&1 | tee "$LOG"
  STATUS=${PIPESTATUS[0]}
  OUTCOME=$(cat "$LM05B_STATUS_FILE" 2>/dev/null || true)
  case "$OUTCOME" in
    finished) STATUS=0 ;;
    stopped) STATUS=3 ;;
    config_refused) STATUS=4 ;;
  esac
  echo "[run] exit status $STATUS${OUTCOME:+ ($OUTCOME)}"
  if [ "$STATUS" -eq 0 ] || [ "$STATUS" -eq 3 ] || [ "$STATUS" -eq 4 ]; then break; fi
  attempt=$((attempt + 1))
  if [ "$attempt" -gt "$MAX_RETRIES" ]; then echo "[run] retries exhausted"; break; fi
  sleep 30
done
rm -f "$LM05B_STATUS_FILE"
bash scripts/pack_wandb_offline.sh || true
if [ "${AUTO_SHUTDOWN:-0}" = "1" ] && [ "$STATUS" -ne 3 ] && [ "$STATUS" -ne 4 ]; then
  echo "[run] AUTO_SHUTDOWN=1: powering off"
  sync; shutdown || /usr/bin/shutdown || echo "[run] shutdown command unavailable"
fi
exit "$STATUS"
