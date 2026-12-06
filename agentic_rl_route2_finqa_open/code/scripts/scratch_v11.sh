#!/bin/bash
# scratch_v11.sh -- H-r2-12 (human, 12-05 05:34): one from-scratch control run in the v1.1 environment
# (S arm, seed 1, 100 steps, same switches as the extension), started after the night chain has finished.
# Exploratory (EVAL_PLAN deviation 6): not part of the T/S/SP comparison. Never touches the test split.
# Env: DRY=1 (print the train command only, no waiting).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
NAME=finrl_scr11_S_k3_s1
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "SCRATCH STOP: $*"; exit 3; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
wait_gpu(){
  local m=99999 i
  for i in $(seq 1 60); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${m:-99999}" -lt 2000 ] && break
    sleep 5
  done
  log "gpu max used MiB: $m"
  [ "${m:-99999}" -lt 2000 ]
}
if [ "$DRY" != 1 ]; then
  L0=$(grep -n "NIGHT START" $ST | tail -1 | cut -d: -f1)
  [ -n "$L0" ] || stop "no night chain found in the status file"
  log "SCRATCH WAIT: $NAME queued behind the night chain"
  n=0
  while :; do
    tail -n +$L0 $ST | grep -qE '\] NIGHT DONE$' && break
    tail -n +$L0 $ST | grep -qE '\] NIGHT STOP:' && stop "night chain stopped; control run not started"
    sleep 30; n=$((n+1))
    [ $n -gt 1440 ] && stop "timeout (12 h) waiting for the night chain"
  done
  sleep 20
  wait_gpu || stop "GPUs not free after the night chain"
  ( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
  [ -e $C/$NAME/dist/latest_checkpointed_iteration.txt ] && stop "$NAME already has a checkpoint"
  n=0
  while :; do
    g=$(free_gb)
    [ "${g:-0}" -ge 20 ] && break
    n=$((n+1)); [ $n -gt 40 ] && stop "only ${g} G free after waiting 40 min"
    sleep 60
  done
  log "scratch $NAME start (free ${g}G)"
fi
env RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1 TRACE_TEXT=1 DRY=$DRY RUN_NAME=$NAME MODE=train ARM=S SEED=1 STEP_BASELINE=phase \
    COST_UNIT=0.0126 NUM_ROLLOUT=100 SAVE_INTERVAL=50 EVAL_INTERVAL=10 bash $V11/run_finrl.sh > $R2/logs/scr11_$NAME.out 2>&1
rc=$?
log "scratch $NAME end rc=$rc"
[ $rc -eq 0 ] || stop "failure in $NAME"
if [ "$DRY" != 1 ]; then
  [ -d $C/$NAME/dist/iter_0000099 ] || stop "$NAME finished without a step-100 checkpoint"
  touch $C/$NAME/DONE
  log "SCRATCH DONE"
fi
