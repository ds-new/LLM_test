#!/bin/bash
# sft2_eval.sh -- after rl3_chain.sh has finished: the SFT2 model (no RL) on the full validation split, twice, in the
# same v1.1 environment as the two final evaluations of the kept RL checkpoint. Tells whether the RL stage adds anything.
# Queued behind the running chain; exits without evaluating if the chain stops with a failure. Never touches the test split.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
RL=finrl_sftrl11c_SP_k3_s1
M=$C/finsft2_train_k3_s1/dist/iter_0000071
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
stop(){ log "SFT2EVAL STOP: $*"; exit 3; }
after_start(){ awk -v k="RL3CHAIN START rl=$RL" 'index($0,k){f=1;next} f' $ST; }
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
[ -d $M ] || stop "missing $M"
log "SFT2EVAL WAIT: queued behind the RL chain"
n=0
while :; do
  after_start | grep -q '\] RL3CHAIN DONE' && break
  after_start | grep -q '\] RL3CHAIN STOP' && stop "the RL chain stopped with a failure; SFT2 evaluation not started"
  sleep 20; n=$((n+1))
  [ $n -gt 720 ] && stop "timeout (4 h) waiting for the RL chain"
done
sleep 15
[ -d $M ] || stop "missing $M"
log "SFT2EVAL START model=$M (full val_k3, v1.1 env, twice)"
for rep in a b; do
  O=$R2/eval/sft2_final_$rep; S=$R2/state/posteval_sft2_final_$rep
  if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then log "sft2 eval $rep: skip (done)"; continue; fi
  wait_gpu || stop "GPUs not free before sft2 eval $rep"
  log "sft2 eval $rep start"
  env "${SW[@]}" MIN_FREE_GB=9 MODELS="sft2_best=$M" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
      STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_sft2_$rep.out 2>&1
  log "sft2 eval $rep end rc=$?"
  grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "sft2 eval $rep did not finish"
  f=$O/sft2_best/val_k3/summary.json
  log "sft2 eval $rep: acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//') strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//')"
done
log "SFT2EVAL DONE"
