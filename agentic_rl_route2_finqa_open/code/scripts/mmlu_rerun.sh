#!/bin/bash
# mmlu_rerun.sh -- deviation 15 addendum (12-06): MMLU again for the five models of the forgetting check with a 256-token
# reply budget (mmlu_v2.py). Queued behind stage 4. General benchmark only; no FinQA split is touched.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; B=$R2/bench; G=$R2/data/general; E=$R2/eval
BASE=$ARL/models/Qwen3-4B-Instruct-2507
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
best_dir(){ local s e; read -r s e < $C/$1/BEST; echo $C/$1/dist/iter_$(printf %07d $s); }
num(){ grep -o "\"$2\": *[0-9.eE+-]*" $1 | head -1 | sed 's/.*: *//' | cut -c1-7; }
M="base=$BASE sft3ep=$C/finsft2_train_k3_s1/dist/iter_0000071 sft3ep_rl=$C/finrl_sftrl11c_SP_k3_s1/dist/iter_0000099"
M="$M sft6mix=$(best_dir finsft3_mix_k3_s1) sft6mix_rl=$(best_dir finrl_sftrl11d_SP_k3_s1)"
log "MMLU2 WAIT: queued behind stage 4"
n=0
while :; do
  grep -qE '\] STAGE4 (DONE|STOP)' $ST && break
  sleep 30; n=$((n+1)); [ $n -gt 4800 ] && { log "MMLU2 STOP: timeout"; exit 3; }
done
sleep 20
for i in $(seq 1 60); do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "${m:-99999}" -lt 2000 ] && break; sleep 5; done
for m in base sft3ep sft3ep_rl sft6mix sft6mix_rl; do
  O=$E/bench_v2/$m/mmlu
  if [ ! -s $O/summary.json ]; then
    env MODELS="$M" MIN_FREE_GB=9 OUT=$E/bench_v2 bash $B/serve_run.sh $m -- sh -c "cd $B && python mmlu_v2.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --task mmlu --data $G/mmlu.jsonl --out $O" > $R2/logs/bench_v2_$m.out 2>&1
    [ -s $O/summary.json ] || { log "MMLU2 STOP: $m failed (see logs/bench_v2_$m.out)"; exit 3; }
  fi
  log "mmlu2 $m: acc=$(num $O/summary.json acc) n=$(num $O/summary.json n) parse_fail=$(num $O/summary.json n_parse_fail)"
done
for m in sft3ep sft3ep_rl sft6mix sft6mix_rl; do
  log "paired mmlu2 $m - base: $(cd $B && python3 mmlu_v2.py pair --a $E/bench_v2/$m/mmlu/rows.jsonl --b $E/bench_v2/base/mmlu/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
done
log "MMLU2 DONE"
