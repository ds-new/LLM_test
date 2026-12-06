#!/bin/bash
# sft_chain.sh -- H-r2-14 (EVAL_PLAN deviation 7): full SFT on the oracle demonstrations (46 steps, only the final save),
# then SFT -> RL: SP arm, v1.1 environment, lr 5e-6, 16 sessions x 8 samples = 128 trajectories per step, 50 steps.
# First failure stops the chain (no retry). Never touches the test split. Env: DRY=1 (print the commands only).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT=finsft_train_k3_s1; RL=finrl_sftrl11_SP_k3_s1
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "SFTCHAIN STOP: $*"; exit 3; }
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
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
[ "$(md5sum < $V11/run_finsft.sh | cut -c1-32)" = 826b9801a76695ec4d5f9c2281eb50b9 ] || stop "run_finsft.sh md5 mismatch"
log "SFTCHAIN START sft=$SFT rl=$RL switches=${SW[*]}"

# ---- 1: SFT, 46 steps (about 2 epochs), in-training eval at steps 0 / 23 / 46, one save (dist + hf) at the end
if [ -f $C/$SFT/DONE ]; then
  log "skip $SFT (DONE)"
else
  [ -e $C/$SFT/dist/latest_checkpointed_iteration.txt ] && stop "$SFT has a checkpoint but no DONE marker"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 18 ] || stop "only ${g} G free before the SFT run"
    wait_gpu || stop "GPUs not free before the SFT run"
  fi
  log "sft $SFT start (free ${g}G)"
  env "${SW[@]}" DRY=$DRY MODE=train SEED=1 NUM_ROLLOUT=46 SAVE_INTERVAL=46 EVAL_INTERVAL=23 \
      bash $V11/run_finsft.sh > $R2/logs/sft_$SFT.out 2>&1
  rc=$?
  log "sft $SFT end rc=$rc"
  [ $rc -eq 0 ] || stop "failure in $SFT"
  if [ "$DRY" != 1 ]; then
    { [ -d $C/$SFT/dist/iter_0000045 ] && [ -f $C/$SFT/hf/iter45/config.json ]; } || stop "$SFT finished without its final checkpoint (dist/iter_0000045 + hf/iter45)"
    touch $C/$SFT/DONE
  fi
fi

# ---- gate: the SFT model must at least work in the environment
if [ "$DRY" != 1 ]; then
  sleep 20
  a=$(grep -o '"eval/val": *[0-9.eE+-]*' $C/$SFT/metrics_all.jsonl | tail -1 | sed 's/.*: *//')
  log "sft in-training evals (sub96, v1.1 env): $(grep -o '"eval/val": *[0-9.eE+-]*' $C/$SFT/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ') last=${a:-none}"
  awk -v a="${a:-0}" 'BEGIN{exit !(a+0 >= 0.20)}' || stop "SFT final eval ${a:-none} < 0.20; RL not started"
fi

# ---- 2: SFT -> RL
if [ -f $C/$RL/DONE ]; then log "skip $RL (DONE)"; log "SFTCHAIN DONE"; exit 0; fi
[ -e $C/$RL/dist/latest_checkpointed_iteration.txt ] && stop "$RL already has a checkpoint"
g=$(free_gb)
if [ "$DRY" != 1 ]; then
  [ "${g:-0}" -ge 10 ] || stop "only ${g} G free before the RL run"
  wait_gpu || stop "GPUs not free before the RL run"
fi
log "rl $RL start (free ${g}G) init=$SFT lr=5e-6 batch=16x8"
env "${SW[@]}" TRACE_TEXT=1 DRY=$DRY RUN_NAME=$RL INIT_FROM=$C/$SFT MODE=train ARM=SP SEED=1 STEP_BASELINE=phase COST_UNIT=0.0126 \
    LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=50 SAVE_INTERVAL=50 EVAL_INTERVAL=10 \
    bash $V11/run_finrl.sh > $R2/logs/sftrl_$RL.out 2>&1
rc=$?
log "rl $RL end rc=$rc"
[ $rc -eq 0 ] || stop "failure in $RL"
if [ "$DRY" != 1 ]; then
  [ -d $C/$RL/dist/iter_0000049 ] || stop "$RL finished without a step-50 checkpoint"
  touch $C/$RL/DONE
fi
log "SFTCHAIN DONE"
