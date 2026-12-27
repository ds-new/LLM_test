#!/usr/bin/env bash
# One ablation worker per GPU, each running single-GPU runs from the shared queue (CLAIM=1 in ablations.sh).
# Small screening models train faster as independent single-GPU runs than as one DDP run over PCIe, and the queue
# finishes in about half the time. Same arguments as ablations.sh (STAGE, MAX_PRIO, DATA, ONLY ...).
#   STAGE=tiny MAX_PRIO=P1 bash scripts/ablations_parallel.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NW=${NWORKERS:-$(nvidia-smi -L 2>/dev/null | wc -l)}
LOG_DIR=${LOG_DIR:-/root/autodl-tmp/logs}; mkdir -p "$LOG_DIR"
pids=()
for ((k = 0; k < NW; k++)); do
  CUDA_VISIBLE_DEVICES=$k NGPU=1 CLAIM=1 bash scripts/ablations.sh > "$LOG_DIR/ablations_gpu$k.log" 2>&1 &
  pids+=($!)
  sleep 60   # stagger the start so the workers do not compile and claim at the same moment
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "[ablations] all workers finished (rc=$rc)"
exit $rc
