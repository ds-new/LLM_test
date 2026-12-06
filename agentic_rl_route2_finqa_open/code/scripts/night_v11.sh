#!/bin/bash
# night_v11.sh -- 12-04 night chain (H-r2-10: the 50 -> 100 extension runs in the v1.1 environment).
#   0  wait for the seed-2 chain (SP_s2 DONE) and free GPUs
#   A  seed-2 diagnostic in the v1.0 environment (r2/finrl), val_k3 full, no test
#   B  the six step-50 checkpoints evaluated in the v1.1 environment (r2/finrl_v11), val_k3 full, no test
#   C  six runs resumed from the v1.0 step-50 checkpoints (steps 50..99) with the v1.1 switches, in new run dirs
#      ckpt/finrl_ext11_<ARM>_k3_s<SEED> (dist/iter_0000049 is a symlink to the v1.0 checkpoint; nothing is written
#      into the v1.0 run dirs)
# First failure stops the chain (no retry). Never touches the test split.
# Env: RUNS ("T:1 S:1 ..."), DRY=1 (phase C only: prepare dirs, print the train commands), SKIP_AB=1 (phase C only).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
ALL="T:1 S:1 SP:1 T:2 S:2 SP:2"
RUNS=${RUNS:-$ALL}
DRY=${DRY:-0}
SKIP_AB=${SKIP_AB:-0}
[ "$DRY" = 1 ] && SKIP_AB=1
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "NIGHT STOP: $*"; exit 3; }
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
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
v11_ready(){
  local n=0
  while [ ! -f $V11/READY ]; do
    sleep 30; n=$((n+1))
    [ $n -gt 180 ] && stop "finrl_v11 not READY after 90 min"
  done
  ( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
}

if [ "$SKIP_AB" != 1 ]; then
  log "NIGHT START runs=$RUNS switches=${SW[*]} TRACE_TEXT=1"
  n=0
  while [ ! -f $C/finrl_train_SP_k3_s2/DONE ]; do
    tail -4 $ST | grep -q "MAIN STOP" && stop "seed-2 chain failed"
    sleep 20; n=$((n+1))
    [ $n -gt 450 ] && stop "timeout waiting for SP_s2 (150 min)"
  done
  for x in $ALL; do
    [ -f $C/finrl_train_${x%:*}_k3_s${x#*:}/DONE ] || stop "missing DONE marker for $x"
  done
  sleep 20
  wait_gpu || stop "GPUs not free after the seed-2 chain"

  # ---- A: seed-2 diagnostic, v1.0 environment
  if grep -q POSTEVAL_DONE $R2/state/posteval_seed2/status.txt 2>/dev/null; then
    log "A: skip (already done)"
  else
    log "A: seed-2 diagnostic (v1.0 env) start"
    env MODELS="T_s2=$C/finrl_train_T_k3_s2 S_s2=$C/finrl_train_S_k3_s2 SP_s2=$C/finrl_train_SP_k3_s2" \
        TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 STD=$R2/state/posteval_seed2 OUT=$R2/eval/diag_seed2 \
        bash $R2/finrl/posteval_finrl.sh > $R2/logs/night_A_diag_seed2.out 2>&1
    log "A: end rc=$?"
    grep -q POSTEVAL_DONE $R2/state/posteval_seed2/status.txt 2>/dev/null || stop "A did not finish"
  fi

  # ---- B: step-50 checkpoints in the v1.1 environment (also the first on-machine run of the v1.1 code)
  v11_ready
  if grep -q POSTEVAL_DONE $R2/state/posteval_v11s50/status.txt 2>/dev/null; then
    log "B: skip (already done)"
  else
    wait_gpu || stop "GPUs not free before B"
    log "B: step-50 checkpoints in the v1.1 env start"
    env "${SW[@]}" \
        MODELS="T_s1=$C/finrl_train_T_k3_s1 S_s1=$C/finrl_train_S_k3_s1 SP_s1=$C/finrl_train_SP_k3_s1 T_s2=$C/finrl_train_T_k3_s2 S_s2=$C/finrl_train_S_k3_s2 SP_s2=$C/finrl_train_SP_k3_s2" \
        TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 STD=$R2/state/posteval_v11s50 OUT=$R2/eval/v11_step50 \
        bash $V11/posteval_finrl.sh > $R2/logs/night_B_v11_step50.out 2>&1
    log "B: end rc=$?"
    grep -q POSTEVAL_DONE $R2/state/posteval_v11s50/status.txt 2>/dev/null || stop "B did not finish"
  fi
  for m in T_s1 S_s1 SP_s1 T_s2 S_s2 SP_s2; do
    f=$R2/eval/v11_step50/$m/val_k3/summary.json
    [ -s $f ] || stop "B: no summary for $m"
    a=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//')
    nq=$(grep -o '"n_questions": *[0-9]*' $f | head -1 | sed 's/.*: *//')
    log "B: $m acc_q=$a n_questions=$nq"
    awk -v a="$a" -v n="$nq" 'BEGIN{exit !(a+0 >= 0.30 && n+0 >= 500)}' || stop "B: $m looks wrong (acc_q=$a n=$nq); extension not started"
  done
fi

# ---- C: extension 50 -> 100 in the v1.1 environment
v11_ready
log "C: extension 50 -> 100 (v1.1 env) runs=$RUNS"
for x in $RUNS; do
  arm=${x%:*}; seed=${x#*:}; old=finrl_train_${arm}_k3_s${seed}; name=finrl_ext11_${arm}_k3_s${seed}
  D0=$C/$old/dist; D=$C/$name/dist
  if [ -f $C/$name/DONE100 ]; then log "skip $name (DONE100)"; continue; fi
  { [ "$(cat $D0/latest_checkpointed_iteration.txt 2>/dev/null)" = 49 ] && [ -d $D0/iter_0000049 ] \
      && [ -f $D0/rollout/global_dataset_state_dict_49.pt ]; } || stop "$old has no step-50 checkpoint"
  if [ ! -f $D/latest_checkpointed_iteration.txt ]; then
    { mkdir -p $D/rollout && ln -sfn $D0/iter_0000049 $D/iter_0000049 \
        && cp $D0/rollout/global_dataset_state_dict_49.pt $D/rollout/ \
        && cp $D0/latest_checkpointed_iteration.txt $D/; } || stop "prep failed for $name"
  fi
  [ "$(cat $D/latest_checkpointed_iteration.txt)" = 49 ] || stop "$name: latest is not 49 (partly trained); not resumed automatically"
  g=$(free_gb)
  [ "${g:-0}" -ge 12 ] || stop "only ${g} G free before $name"
  if [ "$DRY" != 1 ]; then wait_gpu || stop "GPUs not free before $name"; fi
  log "ext $name start (free ${g}G)"
  env "${SW[@]}" TRACE_TEXT=1 DRY=$DRY RUN_NAME=$name MODE=train ARM=$arm SEED=$seed STEP_BASELINE=phase COST_UNIT=0.0126 \
      NUM_ROLLOUT=100 SAVE_INTERVAL=50 EVAL_INTERVAL=10 bash $V11/run_finrl.sh > $R2/logs/ext11_$name.out 2>&1
  rc=$?
  log "ext $name end rc=$rc"
  [ $rc -eq 0 ] || stop "failure in $name"
  if [ "$DRY" != 1 ]; then
    [ -d $D/iter_0000099 ] || stop "$name finished without a step-100 checkpoint"
    touch $C/$name/DONE100
  fi
done
log "NIGHT DONE"
