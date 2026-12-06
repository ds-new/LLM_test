#!/bin/bash
# waits for the seed-1 diagnostic posteval to finish, then removes the temporary DONE markers and starts the seed-2 chain
A=/root/autodl-tmp/arl; R2=$A/r2
log(){ echo "[$(date '+%F %T')] $*"; }
log "handoff waiting for POSTEVAL_DONE"
n=0
while ! grep -q POSTEVAL_DONE $R2/state/posteval/status.txt 2>/dev/null; do
  sleep 10; n=$((n+1))
  if [ $n -gt 180 ]; then log "timeout waiting (30 min); giving up"; exit 3; fi
done
log "POSTEVAL_DONE seen"
for i in $(seq 1 30); do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "$m" -lt 2000 ] && break; sleep 5
done
log "gpu max used MiB: $m"
rm -f $R2/ckpt/finrl_train_T_k3_s2/DONE $R2/ckpt/finrl_train_S_k3_s2/DONE $R2/ckpt/finrl_train_SP_k3_s2/DONE
log "markers removed: $(ls $R2/ckpt/finrl_train_T_k3_s2 $R2/ckpt/finrl_train_S_k3_s2 $R2/ckpt/finrl_train_SP_k3_s2 2>/dev/null | wc -l) files left in seed-2 dirs"
cd $A && bash v2/scripts/env/run_job.sh -n r2_main_rl2 -- env RUNS="T:2 S:2 SP:2" bash r2/scripts/main_rl_chain.sh
log "seed-2 chain launched rc=$?"
