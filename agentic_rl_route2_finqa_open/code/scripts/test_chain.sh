#!/bin/bash
# test_chain.sh -- H-r2-22 (EVAL_PLAN deviation 12): the one use of the test split test_k3, after all training has
# finished. Queued behind rl4_chain.sh. One posteval run over every model that is still on disk: full val_k3 again
# (the script's dev phase, required before its test phase) and then test_k3, v1.1 switches for every model, greedy,
# one pass. The test phase is guarded by posteval's own TEST_LOCK (never evaluated twice). test_k1 stays unused.
# Exits without touching the test split if an earlier stage stopped with a failure.
# Env: DRY=1 (posteval dry run over the models that exist now; no waiting, nothing evaluated, no lock).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
BASE=$ARL/models/Qwen3-4B-Instruct-2507
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT3=finsft3_mix_k3_s1; RL4=finrl_sftrl11d_SP_k3_s1
OUT=$R2/eval/final_test; STD=$R2/state/posteval_final_test
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "TESTCHAIN STOP: $*"; exit 3; }
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
[ -f $R2/scripts/paired_cmp.py ] || stop "missing paired_cmp.py"
if [ "$DRY" != 1 ]; then
  log "TESTCHAIN WAIT: queued behind the RL4 chain"
  n=0
  while :; do
    grep -q '\] RL4CHAIN DONE' $ST && break
    grep -qE '\] (SFT3CHAIN|RL4CHAIN) STOP' $ST && stop "an earlier stage stopped with a failure; test split not touched"
    sleep 20; n=$((n+1))
    [ $n -gt 1260 ] && stop "timeout (7 h) waiting for the RL4 chain"
  done
  sleep 15
fi
[ -e $OUT/test/TEST_DONE ] && stop "$OUT/test/TEST_DONE exists: the test split was already evaluated"
M="base=$BASE"
for a in T_s1 S_s1 S_s2 SP_s2; do
  d=$C/finrl_train_${a%_s*}_k3_s${a#*_s}/dist/iter_0000049
  [ -d $d ] || stop "missing $d"
  M="$M rl_$a=$d"
done
d=$C/finsft_train_k3_s1/hf/iter45; [ -f $d/config.json ] || stop "missing $d"; M="$M sft2ep=$d"
d=$C/finsft2_train_k3_s1/dist/iter_0000071; [ -d $d ] || stop "missing $d"; M="$M sft3ep=$d"
d=$C/finrl_sftrl11c_SP_k3_s1/dist/iter_0000099; [ -d $d ] || stop "missing $d"; M="$M sft3ep_rl=$d"
if [ "$DRY" != 1 ]; then
  read -r s3 e3 < $C/$SFT3/BEST; d=$C/$SFT3/dist/iter_$(printf %07d $s3); [ -d $d ] || stop "missing $d"; M="$M sft6mix=$d"
  read -r s4 e4 < $C/$RL4/BEST;  d=$C/$RL4/dist/iter_$(printf %07d $s4);  [ -d $d ] || stop "missing $d"; M="$M sft6mix_rl=$d"
  log "TESTCHAIN START models: $(echo $M | tr ' ' '\n' | cut -d= -f1 | tr '\n' ' ') (sft6mix = step $((s3+1)) eval $e3; sft6mix_rl = step $((s4+1)) eval $e4)"
fi
env "${SW[@]}" DRY=$DRY MIN_FREE_GB=9 MODELS="$M" TASKS_DEV="val_k3" TASKS_TEST="test_k3" SKIP_TEST=0 \
    ARMS="T=rl_T_s1 S=rl_S_s1,rl_S_s2 SP=rl_SP_s2" BASE=base \
    COMPARE="sft3ep_rl:sft3ep sft6mix:sft3ep sft6mix_rl:sft3ep_rl sft6mix_rl:sft6mix sft3ep:rl_S_s1 sft3ep:sft2ep" \
    STD=$STD OUT=$OUT bash $V11/posteval_finrl.sh > $R2/logs/final_test.out 2>&1
rc=$?
[ "$DRY" = 1 ] && { tail -40 $R2/logs/final_test.out; log "TESTCHAIN DONE (dry) rc=$rc"; exit 0; }
log "posteval (val_k3 + test_k3) end rc=$rc"
[ -e $OUT/test/TEST_DONE ] || stop "test phase did not finish (see logs/final_test.out and $STD/status.txt)"
for m in $(echo $M | tr ' ' '\n' | cut -d= -f1); do
  line="$m"
  for t in val_k3 test_k3; do
    f=$OUT/$m/$t/summary.json
    line="$line  $t acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//' | cut -c1-6) strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//' | cut -c1-6)"
  done
  log "result $line"
done
for p in sft3ep_rl:sft3ep sft6mix_rl:sft3ep_rl sft6mix:sft3ep sft6mix_rl:sft6mix sft3ep:rl_S_s1; do
  a=${p%:*}; b=${p#*:}
  log "paired test_k3 $a - $b: $(python3 $R2/scripts/paired_cmp.py $OUT/$a/test_k3/rejudge.jsonl $OUT/$b/test_k3/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
done
log "TESTCHAIN DONE"
