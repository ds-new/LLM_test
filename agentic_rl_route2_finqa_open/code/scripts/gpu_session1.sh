#!/bin/bash
# gpu_session1.sh -- first GPU session of route 2 (re-run on the REDACTED host after the memory-starved host failed):
# (1) v2 short per-step-credit bug-check run, (2) FinQA first-GPU stages (pre roll3 roll1 train_sp base_eval).
# Start: bash /root/autodl-tmp/arl/v2/scripts/env/run_job.sh -n r2_session1 -- bash /root/autodl-tmp/arl/r2/scripts/gpu_session1.sh
set -u
R2=/root/autodl-tmp/arl/r2; ST=$R2/state/session1_status.txt; mkdir -p $R2/state $R2/logs
log(){ echo "[$(date '+%F %T')] $*" >> $ST; }
( while :; do echo "$(date '+%T') avail=$(awk '/MemAvailable/{printf "%.1f",$2/1048576}' /proc/meminfo) ours=$(awk '{printf "%.1f",$1/1073741824}' /sys/fs/cgroup/memory.current) ours_anon=$(awk '/^anon /{printf "%.1f",$2/1073741824}' /sys/fs/cgroup/memory.stat) ours_shm=$(awk '/^shmem /{printf "%.1f",$2/1073741824}' /sys/fs/cgroup/memory.stat) gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' '/')"; sleep 10; done ) >> $R2/logs/mem_watch.log 2>&1 &
MW=$!
log "SESSION1 START host=$(hostname | cut -c18-)"
bash $R2/algo/sqlrl2/short_train_r2.sh > $R2/logs/session1_short_train.out 2>&1; rc1=$?
log "short_train END rc=$rc1"
sleep 20
CONTINUE_ON_FAIL=1 bash $R2/finrl/gpu_first_finrl.sh > $R2/logs/session1_gpu_first.out 2>&1; rc2=$?
log "gpu_first END rc=$rc2"
kill $MW 2>/dev/null
log "SESSION1 DONE rc1=$rc1 rc2=$rc2"
