#!/bin/bash
# EVAL_PLAN_R2 9.1: continue the six comparison runs from their step-50 checkpoints to 100 steps (same script, same
# hyper-parameters, constant lr; optimizer state is rebuilt). Sequential; stops at the first failure.
R2=/root/autodl-tmp/arl/r2; ST=$R2/state/main_status.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
RUNS=${RUNS:-"T:1 S:1 SP:1 T:2 S:2 SP:2"}
log "EXT START runs=$RUNS (50 -> 100 steps)"
for x in $RUNS; do
  arm=${x%:*}; seed=${x#*:}; name=finrl_train_${arm}_k3_s${seed}; D=$R2/ckpt/$name
  if [ -f $D/DONE100 ]; then log "skip $name (DONE100)"; continue; fi
  if [ "$(cat $D/dist/latest_checkpointed_iteration.txt 2>/dev/null)" != 49 ] || [ ! -d $D/dist/iter_0000049 ]; then log "EXT STOP: $name has no step-50 checkpoint"; exit 4; fi
  log "ext $name start"
  env DRY=${DRY:-0} MODE=train ARM=$arm SEED=$seed STEP_BASELINE=phase COST_UNIT=0.0126 NUM_ROLLOUT=100 SAVE_INTERVAL=50 EVAL_INTERVAL=10 bash $R2/finrl/run_finrl.sh > $R2/logs/ext_$name.out 2>&1
  rc=$?
  log "ext $name end rc=$rc"
  if [ $rc -ne 0 ]; then log "EXT STOP (failure in $name)"; exit $rc; fi
  [ "${DRY:-0}" = 1 ] || touch $D/DONE100
done
log "EXT DONE"
