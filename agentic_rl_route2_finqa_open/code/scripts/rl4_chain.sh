#!/bin/bash
# rl4_chain.sh -- H-r2-20 (EVAL_PLAN deviation 11): an RL stage after the SFT3 run of sft3_chain.sh, same recipe as
# rl3_chain.sh (SP arm, v1.1 switches, lr 5e-6 with 5% warmup + cosine decay to 1e-6, 16 x 8 trajectories per step,
# 100 steps, a checkpoint every 10 steps, best by in-training evaluation kept), then the kept checkpoint twice on the
# full validation split. Waits until sft3_chain.sh has finished. First failure stops the chain. Never touches the test split.
# Env: DRY=1 (print the train commands only).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
BASE=$ARL/models/Qwen3-4B-Instruct-2507
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT=finsft3_mix_k3_s1
RL=finrl_sftrl11d_SP_k3_s1
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "RL4CHAIN STOP: $*"; exit 3; }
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
keeper_start(){ # run_dir [--drop-hf]
  rm -f "$1/.keeper_stop"
  nohup nice -n 10 python3 $KEEPER "$@" --stop-file "$1/.keeper_stop" --log $CLOG >> "$1/keeper.log" 2>&1 < /dev/null &
  KPID=$!
}
keeper_finish(){ # run_dir [--drop-hf]: stop the loop, wait for the exporter, one last pass
  touch "$1/.keeper_stop"
  local i; for i in $(seq 1 20); do kill -0 $KPID 2>/dev/null || break; sleep 3; done
  sleep 25
  python3 $KEEPER "$@" --once --log $CLOG >> "$1/keeper.log" 2>&1
}
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
[ -f $KEEPER ] || stop "missing $KEEPER"
if [ "$DRY" != 1 ]; then
  log "RL4CHAIN WAIT: queued behind the SFT3 chain"
  n=0
  while :; do
    grep -q '\] SFT3CHAIN DONE' $ST && break
    grep -q '\] SFT3CHAIN STOP' $ST && stop "the SFT3 chain stopped with a failure; RL not started"
    sleep 20; n=$((n+1))
    [ $n -gt 720 ] && stop "timeout (4 h) waiting for the SFT3 chain"
  done
  [ -f $C/$SFT/DONE ] && [ -s $C/$SFT/BEST ] || stop "$SFT has no DONE / BEST"
  sleep 15
fi
log "RL4CHAIN START rl=$RL switches=${SW[*]} lr=5e-6 warmup 5% cosine->1e-6, 100 steps"

# ---- the SFT starting point: the checkpoint kept by the SFT3 run
INIT=$C/$SFT; ISTEP=23; IEV=0
if [ "$DRY" != 1 ]; then
  read -r ISTEP IEV < $C/$SFT/BEST
  log "sft evals (sub96, v1.1 env): $(grep -o '"eval/val": *[0-9.eE+-]*' $C/$SFT/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ') best: step $((ISTEP+1)) eval $IEV"
  awk -v a="$IEV" 'BEGIN{exit !(a+0 >= 0.45)}' || stop "best SFT3 eval $IEV < 0.45; RL not started"
  [ -d $INIT/dist/iter_$(printf %07d $ISTEP) ] || stop "missing $INIT/dist/iter_$(printf %07d $ISTEP)"
fi

# ---- 2: SFT -> RL, a checkpoint every 10 steps, best by in-training evaluation kept
if [ -f $C/$RL/DONE ]; then
  log "skip $RL (DONE)"
else
  [ -e $C/$RL/dist/latest_checkpointed_iteration.txt ] && stop "$RL already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 18 ] || stop "only ${g} G free before the RL run"
    wait_gpu || stop "GPUs not free before the RL run"
    mkdir -p $C/$RL; keeper_start $C/$RL
  fi
  log "rl $RL start (free ${g}G) init=$INIT step=$((ISTEP+1)) eval=$IEV lr=5e-6 (warmup 5%, cosine to 1e-6) batch=16x8 steps=100"
  env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 DRY=$DRY RUN_NAME=$RL INIT_FROM=$INIT INIT_STEP=$ISTEP HF_CKPT=$BASE MODE=train ARM=SP SEED=1 \
      STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
      EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" \
      bash $V11/run_finrl.sh > $R2/logs/sftrl_$RL.out 2>&1
  rc=$?
  log "rl $RL end rc=$rc"
  if [ "$DRY" != 1 ]; then
    keeper_finish $C/$RL
    [ $rc -eq 0 ] || stop "failure in $RL"
    [ -s $C/$RL/BEST ] || stop "$RL: no evaluated checkpoint"
    touch $C/$RL/DONE
  else
    [ $rc -eq 0 ] || stop "failure in $RL (dry)"
  fi
fi
[ "$DRY" = 1 ] && { log "RL4CHAIN DONE (dry)"; exit 0; }
read -r RSTEP REV < $C/$RL/BEST
log "rl evals (sub96, v1.1 env): $(grep -o '"eval/val": *[0-9.eE+-]*' $C/$RL/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ') kept: step $((RSTEP+1)) eval $REV"

# ---- 3: the kept RL checkpoint on the full validation split, twice (the evaluation is not exactly repeatable)
for rep in a b; do
  O=$R2/eval/sftrl2_final_$rep; S=$R2/state/posteval_sftrl2_final_$rep
  if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then log "rl4 final eval $rep: skip (done)"; continue; fi
  wait_gpu || stop "GPUs not free before final eval $rep"
  log "rl4 final eval $rep start (full val_k3, v1.1 env)"
  env "${SW[@]}" MIN_FREE_GB=9 MODELS="sftrl2_best=$C/$RL/dist/iter_$(printf %07d $RSTEP)" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
      STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_sftrl2_$rep.out 2>&1
  log "rl4 final eval $rep end rc=$?"
  grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "final eval $rep did not finish"
  f=$O/sftrl2_best/val_k3/summary.json
  log "rl4 final eval $rep: acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//') strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//')"
done
log "RL4CHAIN DONE"
