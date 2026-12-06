#!/bin/bash
# del_two.sh -- human approval 12-05 23:16: the checkpoints of the full-reasoning SFT (finsft_full_k3_s1) and of the
# control SFT (finsft3c_oracle_k3_s1) may be deleted. Done only after round 2 has finished AND each model's full-val
# results (two passes) and its test_k1 result exist. Only dist/iter_* and hf/* of these two runs; logs, metrics, BEST kept.
set -u
R2=/root/autodl-tmp/arl/r2; C=$R2/ckpt; E=$R2/eval; ST=$R2/state/main_status.txt; CLOG=$R2/logs/cleanup.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
log "DELTWO WAIT: queued behind round 2"
n=0
while :; do
  grep -qE '\] ROUND2 (DONE|STOP)' $ST && break
  sleep 30; n=$((n+1)); [ $n -gt 2400 ] && { log "DELTWO STOP: timeout"; exit 3; }
done
grep -q '\] ROUND2 DONE' $ST || { log "DELTWO STOP: round 2 did not finish cleanly; nothing deleted"; exit 3; }
for pair in finsft_full_k3_s1:sftfull:sftfull finsft3c_oracle_k3_s1:sft3c:sft3c; do
  run=${pair%%:*}; rest=${pair#*:}; tag=${rest%%:*}; tm=${rest#*:}
  ok=1
  for f in $E/${tag}_final_a/${tag}_best/val_k3/summary.json $E/${tag}_final_b/${tag}_best/val_k3/summary.json $E/final_test_k1/$tm/test_k1/summary.json; do
    [ -s $f ] || { ok=0; log "DELTWO: $run kept (missing $f)"; }
  done
  [ $ok = 1 ] || continue
  for d in $C/$run/dist/iter_* $C/$run/hf/*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $run/${d#$C/$run/} (human approval 12-05 23:16, after its full-val and test_k1 results were recorded)" | tee -a $CLOG
  done
  log "DELTWO: $run checkpoint deleted"
done
log "DELTWO DONE; free $(df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9)G"
