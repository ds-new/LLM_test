#!/bin/bash
# formal RL runs of route 2 (EVAL_PLAN_R2), sequential; stops at the first failure
R2=/root/autodl-tmp/arl/r2; ST=$R2/state/main_status.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
RUNS=${RUNS:-"T:1 S:1 SP:1 T:2 S:2 SP:2"}
log "MAIN START runs=$RUNS host=$(hostname | cut -c1-6)"
for x in $RUNS; do
  arm=${x%:*}; seed=${x#*:}; name=finrl_train_${arm}_k3_s${seed}
  if [ -f $R2/ckpt/$name/DONE ]; then log "skip $name (DONE)"; continue; fi
  log "run $name start"
  env DRY=${DRY:-0} MODE=train ARM=$arm SEED=$seed STEP_BASELINE=phase COST_UNIT=0.0126 NUM_ROLLOUT=50 SAVE_INTERVAL=30 EVAL_INTERVAL=10 bash $R2/finrl/run_finrl.sh > $R2/logs/main_$name.out 2>&1
  rc=$?
  log "run $name end rc=$rc"
  if [ $rc -ne 0 ]; then log "MAIN STOP (failure in $name)"; exit $rc; fi
  [ "${DRY:-0}" = 1 ] || touch $R2/ckpt/$name/DONE
done
log "MAIN DONE"
