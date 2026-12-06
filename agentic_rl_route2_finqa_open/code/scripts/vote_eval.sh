#!/bin/bash
# vote_eval.sh -- H-r2-24 (EVAL_PLAN deviation 14): how much does plurality voting add for the final model on the
# validation split? 8 sampled runs (temperature 1.0, seeds 1..8) of the RL4 best checkpoint on the full val_k3, then
# vote_agg.py. Queued behind round2_chain.sh (runs after ROUND2 DONE or ROUND2 STOP). Validation only; no test split.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
RL4=finrl_sftrl11d_SP_k3_s1
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
stop(){ log "VOTEEVAL STOP: $*"; exit 3; }
[ "$(grep -c -- '--temperature ${EVAL_TEMP:-0} --top-p 1.0 --seed ${EVAL_SEED:-0}' $V11/posteval_vote.sh)" = 1 ] || stop "posteval_vote.sh not prepared"
log "VOTEEVAL WAIT: queued behind round 2"
n=0
while :; do
  grep -qE '\] ROUND2 (DONE|STOP)' $ST && break
  sleep 30; n=$((n+1))
  [ $n -gt 2400 ] && stop "timeout (20 h) waiting for round 2"
done
sleep 20
read -r s e < $C/$RL4/BEST; M=$C/$RL4/dist/iter_$(printf %07d $s)
[ -d $M ] || stop "missing $M"
log "VOTEEVAL START model=$M temperature=1.0 seeds 1..8 (full val_k3)"
F=""
for seed in 1 2 3 4 5 6 7 8; do
  O=$R2/eval/vote_s$seed; S=$R2/state/posteval_vote_s$seed
  if ! grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then
    env "${SW[@]}" EVAL_TEMP=1.0 EVAL_SEED=$seed MIN_FREE_GB=9 MODELS="final=$M" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 STD=$S OUT=$O bash $V11/posteval_vote.sh > $R2/logs/vote_s$seed.out 2>&1
    grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "seed $seed did not finish"
  fi
  grep -q '"temperature": 1.0' $O/final/val_k3/summary.json || stop "seed $seed: temperature is not 1.0 in summary.json"
  F="$F $O/final/val_k3/rejudge.jsonl"
  log "vote seed $seed: acc_q=$(grep -o '"acc_q": *[0-9.]*' $O/final/val_k3/summary.json | head -1 | sed 's/.*: *//' | cut -c1-6)"
done
python3 $R2/scripts/vote_agg.py $F 2>&1 | while read -r line; do log "vote val_k3: $line"; done
log "VOTEEVAL DONE"
