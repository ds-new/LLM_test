#!/bin/bash
# rl3_chain.sh -- H-r2-17 (EVAL_PLAN deviation 9): the RL stage after the SFT2 run of sft2_chain.sh, with learning-rate
# warmup + cosine decay and 100 steps (a checkpoint every 10 steps, best by in-training evaluation kept), then the kept
# checkpoint twice on the full validation split. Waits until sft2_chain.sh has stopped at its (blocked) RL stage.
# First failure stops the chain. Never touches the test split.
# Env: DRY=1 (print the train commands only).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
BASE=$ARL/models/Qwen3-4B-Instruct-2507
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT=finsft2_train_k3_s1; OLD=finsft_train_k3_s1; OLD_STEP=45; OLD_EVAL=0.5104
RL=finrl_sftrl11c_SP_k3_s1; BLOCKED=finrl_sftrl11b_SP_k3_s1
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "RL3CHAIN STOP: $*"; exit 3; }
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
  log "RL3CHAIN WAIT: queued behind the SFT2 run"
  n=0
  while :; do
    grep -qE "\\] SFT2CHAIN STOP: $BLOCKED already has a checkpoint" $ST && break
    grep -qE '\] SFT2CHAIN (STOP|DONE)' $ST && stop "sft2 chain ended in an unexpected way; RL not started"
    sleep 20; n=$((n+1))
    [ $n -gt 540 ] && stop "timeout (3 h) waiting for the SFT2 run"
  done
  [ -f $C/$SFT/DONE ] && [ -s $C/$SFT/BEST ] || stop "$SFT has no DONE / BEST"
  sleep 15
fi
log "RL3CHAIN START rl=$RL switches=${SW[*]} lr=5e-6 warmup 5% cosine->1e-6, 100 steps"

# ---- choose the SFT starting point: best of the new run, or the 12-05 morning SFT model if that one evaluated higher
INIT=$C/$SFT; ISTEP=23; IEV=0
if [ "$DRY" != 1 ]; then
  read -r ISTEP IEV < $C/$SFT/BEST
  log "sft evals (sub96, v1.1 env): $(grep -o '"eval/val": *[0-9.eE+-]*' $C/$SFT/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ') best: step $((ISTEP+1)) eval $IEV"
  if awk -v a="$IEV" -v b="$OLD_EVAL" 'BEGIN{exit !(b+0 > a+0)}' && [ -d $C/$OLD/dist/iter_$(printf %07d $OLD_STEP) ]; then
    log "the earlier SFT model ($OLD step $((OLD_STEP+1)), eval $OLD_EVAL) is higher; RL starts from it"
    INIT=$C/$OLD; ISTEP=$OLD_STEP; IEV=$OLD_EVAL
  fi
  awk -v a="$IEV" 'BEGIN{exit !(a+0 >= 0.20)}' || stop "best SFT eval $IEV < 0.20; RL not started"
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
[ "$DRY" = 1 ] && { log "RL3CHAIN DONE (dry)"; exit 0; }
read -r RSTEP REV < $C/$RL/BEST
log "rl evals (sub96, v1.1 env): $(grep -o '"eval/val": *[0-9.eE+-]*' $C/$RL/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' ') kept: step $((RSTEP+1)) eval $REV"

# ---- 3: the kept RL checkpoint on the full validation split, twice (the evaluation is not exactly repeatable)
for rep in a b; do
  O=$R2/eval/sftrl_final_$rep; S=$R2/state/posteval_sftrl_final_$rep
  if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then log "final eval $rep: skip (done)"; continue; fi
  wait_gpu || stop "GPUs not free before final eval $rep"
  log "final eval $rep start (full val_k3, v1.1 env)"
  env "${SW[@]}" MIN_FREE_GB=9 MODELS="sftrl_best=$C/$RL/dist/iter_$(printf %07d $RSTEP)" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
      STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_sftrl_$rep.out 2>&1
  log "final eval $rep end rc=$?"
  grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "final eval $rep did not finish"
  f=$O/sftrl_best/val_k3/summary.json
  log "final eval $rep: acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//') strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//')"
done
log "RL3CHAIN DONE"
