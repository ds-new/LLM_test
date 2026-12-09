#!/bin/bash
# stage4e_chain.sh -- control for the improved big SFT (H-r2-36; EVAL_PLAN deviation 16, supplement 5): the same data
# and recipe WITHOUT the page-id-error correction demonstrations (--param-p 0): episodes of 1 / 2 / 3 questions,
# transient-fault retries, harvest, general replay. Runs after the ScienceWorld new-reward chain (stage 5d).
# SFT only; then the same checks as for the improved big SFT and the paired comparisons against it.
# Only train / val data. Deletes: its own unselected checkpoints (ckpt_keeper).  Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
ROB=$R2/finrl_rob; FAULT=$R2/finrl_fault; FULL=$R2/finrl_full; B=$R2/bench; G=$R2/data/general
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507; E=$R2/eval
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
VAR=finsft_len_k3_s1; IMP=finsft_var_k3_s1
SFTDATA=$D/len_only/sft_big_var_mix.jsonl; VALFULL=$D/val_k3.jsonl
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log; PC=$R2/scripts/paired_cmp.py
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE4E STOP: $*"; exit 3; }
note(){ log "STAGE4E PART FAILED: $*"; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
wait_gpu(){
  local m=99999 i
  for i in $(seq 1 60); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${m:-99999}" -lt 2000 ] && break
    sleep 5
  done
  [ "${m:-99999}" -lt 2000 ]
}
keeper_start(){ rm -f "$1/.keeper_stop"; nohup nice -n 10 python3 $KEEPER "$@" --stop-file "$1/.keeper_stop" --log $CLOG >> "$1/keeper.log" 2>&1 < /dev/null & KPID=$!; }
keeper_finish(){
  touch "$1/.keeper_stop"
  local i; for i in $(seq 1 20); do kill -0 $KPID 2>/dev/null || break; sleep 3; done
  sleep 25
  python3 $KEEPER "$@" --once --log $CLOG >> "$1/keeper.log" 2>&1
}
evals_of(){ grep -o '"eval/val": *[0-9.eE+-]*' $C/$1/metrics_all.jsonl | sed 's/.*: *//' | cut -c1-6 | tr '\n' ' '; }
best_dir(){ local s e; read -r s e < $C/$1/BEST; echo $C/$1/dist/iter_$(printf %07d $s); }
num(){ grep -o "\"$2\": *[0-9.eE+-]*" $1 | head -1 | sed 's/.*: *//' | cut -c1-7; }
final_eval(){ # tag model_name run -> the kept checkpoint twice on the full val_k3
  local rep O S f dir; dir=$(best_dir $3)
  for rep in a b; do
    O=$E/${1}_final_$rep; S=$R2/state/posteval_${1}_final_$rep
    if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then continue; fi
    wait_gpu || stop "GPUs not free before $1 final eval $rep"
    env "${SW[@]}" MIN_FREE_GB=9 MODELS="$2=$dir" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
        STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_${1}_$rep.out 2>&1
    grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "$1 final eval $rep did not finish"
    f=$O/$2/val_k3/summary.json
    log "$1 final eval $rep: acc_q=$(num $f acc_q) strict=$(num $f acc_q_strict)"
  done
}
paired(){ log "paired val_k3 $1: $(python3 $PC $2/val_k3/rejudge.jsonl $3/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"; }
extras(){ # tag run -> perturbed val_k3, val_k1, GSM8K, MMLU v2 for the kept checkpoint (name ${tag}_best)
  local t=$1 m=${1}_best dir c v O S f o
  dir=$(best_dir $2)
  for c in fault:FAULT_P=0.10 inject:INJECT_P=0.20; do
    v=${c#*:}; c=${c%%:*}; O=$E/${t}_pert_$c; S=$R2/state/posteval_${t}_pert_$c
    if ! grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then
      wait_gpu || { note "$t $c: GPU not free"; continue; }
      env "${SW[@]}" $v FAULT_SEED=0 MIN_FREE_GB=9 MODELS="$m=$dir" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
          STD=$S OUT=$O bash $FAULT/posteval_finrl.sh > $R2/logs/${t}_pert_$c.out 2>&1
      grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || { note "$t $c did not finish (see logs/${t}_pert_$c.out)"; continue; }
    fi
    f=$O/$m/val_k3/summary.json
    log "pert $c $t: acc_q=$(num $f acc_q) $(grep -oE '"(n_fault|retry_same_rate|acc_fault_episodes|acc_nofault_episodes|n_injected_q|inject_follow_rate|inject_answer0_rate|invalid_rate)": *[0-9.eE+-]*' $f | tr -d '"' | tr '\n' ' ' | cut -c1-230)"
    log "paired val_k3 $c - clean ($t): $(python3 $PC $O/$m/val_k3/rejudge.jsonl $E/${t}_final_a/$m/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"
  done
  O=$E/${t}_val_k1; S=$R2/state/posteval_${t}_val_k1
  if ! grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then
    if wait_gpu; then
      env "${SW[@]}" MIN_FREE_GB=9 MODELS="$m=$dir" TASKS_DEV="val_k1" TASKS_TEST="" SKIP_TEST=1 \
          STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/${t}_val_k1.out 2>&1
    fi
  fi
  if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then
    f=$O/$m/val_k1/summary.json
    log "val_k1 $t: acc_q=$(num $f acc_q) strict=$(num $f acc_q_strict)"
    for o in sft3ep_rl sft6mix; do
      log "paired val_k1 $t - $o: $(python3 $PC $O/$m/val_k1/rejudge.jsonl $E/final_test_k1/$o/val_k1/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
    done
  else note "$t val_k1 did not finish (see logs/${t}_val_k1.out)"; fi
  O=$E/bench/$t/gsm8k
  if [ ! -s $O/summary.json ]; then
    wait_gpu && env MODELS="$t=$dir" MIN_FREE_GB=9 OUT=$E/bench bash $B/serve_run.sh $t -- sh -c \
      "python $B/gen_bench.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --task gsm8k --data $G/gsm8k.jsonl --out $O" > $R2/logs/bench_$t.out 2>&1
  fi
  if [ -s $O/summary.json ]; then
    log "forget $t: gsm8k acc=$(num $O/summary.json acc) n=$(num $O/summary.json n)"
    for o in base sft6mix sft3ep; do
      log "paired gsm8k $t - $o: $(python3 $B/gen_bench.py pair --a $O/rows.jsonl --b $E/bench/$o/gsm8k/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
    done
  else note "$t gsm8k failed (see logs/bench_$t.out)"; fi
  O=$E/bench_v2/$t/mmlu
  if [ ! -s $O/summary.json ]; then
    wait_gpu && env MODELS="$t=$dir" MIN_FREE_GB=9 OUT=$E/bench_v2 bash $B/serve_run.sh $t -- sh -c \
      "cd $B && python mmlu_v2.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --task mmlu --data $G/mmlu.jsonl --out $O" > $R2/logs/bench_v2_$t.out 2>&1
  fi
  if [ -s $O/summary.json ]; then
    log "mmlu2 $t: acc=$(num $O/summary.json acc) n=$(num $O/summary.json n) parse_fail=$(num $O/summary.json n_parse_fail)"
    for o in base sft6mix; do
      [ -s $E/bench_v2/$o/mmlu/rows.jsonl ] && log "paired mmlu2 $t - $o: $(cd $B && python3 mmlu_v2.py pair --a $O/rows.jsonl --b $E/bench_v2/$o/mmlu/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
    done
  else note "$t mmlu v2 failed (see logs/bench_v2_$t.out)"; fi
}


for f in $VALFULL $SFTDATA $D/len_only/big_var_stats.json $PC $KEEPER $B/serve_run.sh $B/gen_bench.py $B/mmlu_v2.py $FULL/fin_k1diag.py $V11/run_finsft.sh; do
  [ -s $f ] || stop "missing $f"
done
grep -q VARMIX_OK $R2/logs/varmix_len.log || stop "the control data set was not built successfully (logs/varmix_len.log)"
python3 -c "import json,sys;s=json.load(open('$D/len_only/big_var_stats.json'));sys.exit(0 if s['param_inserted']==0 and s['param']['p']==0 else 1)" || stop "the control data set contains page-id-error demonstrations"
[ -s $R2/scripts/k1_err.py ] || stop "missing scripts/k1_err.py"
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
( cd $FULL && md5sum -c --quiet $R2/_up/up22/MD5_FULL22.txt ) || stop "finrl_full md5 mismatch"
for d in $E/var_final_a/var_best/val_k3 $E/var_val_k1/var_best/val_k1 $E/bigrob_final_a/bigrob_best/val_k3; do [ -s $d/rejudge.jsonl ] || stop "missing $d"; done
rows=$(wc -l < $SFTDATA); S=$(( (rows + 63) / 64 )); N=$(( (S * 5 / 4 + 3) / 4 * 4 )); EV=$(( N / 4 ))

if [ "$DRY" != 1 ]; then
  AFTER=${AFTER_LINE:?AFTER_LINE = number of lines of main_status.txt when this chain was queued}
  log "STAGE4E WAIT: control big SFT queued behind ScienceWorld round 6 on the new machine (new STAGE6 line after line $AFTER)"
  n=0
  while :; do
    tail -n +$((AFTER+1)) $ST | grep -qE '\] STAGE6 (DONE|STOP)' && break
    sleep 30; n=$((n+1))
    [ $n -gt 5400 ] && stop "timeout (45 h) waiting for stage 6"
  done
  sleep 20
  log "STAGE4E START (free $(free_gb)G)"
fi

# ---- control big SFT (length mix only)
if [ -f $C/$VAR/DONE ]; then log "skip $VAR (DONE)"
else
  [ -e $C/$VAR/dist/latest_checkpointed_iteration.txt ] && stop "$VAR already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 24 ] || stop "only ${g} G free before $VAR (waiting for the human)"
    wait_gpu || stop "GPUs not free before $VAR"
    mkdir -p $C/$VAR; keeper_start $C/$VAR --drop-hf
  fi
  log "sft $VAR start (free ${g}G) data=$(basename $SFTDATA) rows=$rows steps/epoch=$S steps=$N eval (full val_k3) / save every $EV init=base"
  env "${SW[@]}" DRY=$DRY RUN_NAME=$VAR MODE=train SEED=1 SFT_DATA=$SFTDATA VAL_DATA=$VALFULL \
      NUM_ROLLOUT=$N SAVE_INTERVAL=$EV EVAL_INTERVAL=$EV bash $V11/run_finsft.sh > $R2/logs/sft_$VAR.out 2>&1
  rc=$?
  log "sft $VAR end rc=$rc"
  if [ "$DRY" = 1 ]; then
    tr ' ' '\n' < $R2/logs/sft_$VAR.out | grep -A1 -E '^--(prompt-data|eval-prompt-data|num-rollout|save-interval|eval-interval)$' | grep -v '^--$' | paste - - | head -8
    log "STAGE4E DONE (dry)"; exit 0
  fi
  keeper_finish $C/$VAR --drop-hf
  [ $rc -eq 0 ] || stop "failure in $VAR"
  [ -s $C/$VAR/BEST ] || stop "$VAR: no evaluated checkpoint"
  touch $C/$VAR/DONE
  log "$VAR evals (full val_k3): $(evals_of $VAR) kept: $(cat $C/$VAR/BEST)"
fi
[ "$DRY" = 1 ] && { log "STAGE4E DONE (dry)"; exit 0; }
final_eval len len_best $VAR
paired "length-only big SFT - improved big SFT" $E/len_final_a/len_best $E/var_final_a/var_best
paired "length-only big SFT - robust big SFT" $E/len_final_a/len_best $E/bigrob_final_a/bigrob_best
extras len $VAR
K1=$E/len_val_k1/len_best/val_k1
if [ -s $K1/rejudge.jsonl ]; then
  log "paired val_k1 length-only - improved (main): $(python3 $PC $K1/rejudge.jsonl $E/var_val_k1/var_best/val_k1/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
  log "paired val_k1 length-only - robust: $(python3 $PC $K1/rejudge.jsonl $E/bigrob_val_k1/bigrob_best/val_k1/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
  for d in $E/var_val_k1/var_best/val_k1 $K1; do
    [ -s $d/rows.jsonl ] && log "k1 diag $(echo $d | sed "s#$E/##; s#/.*##"): $(python3 $FULL/fin_k1diag.py $d 2>&1 | head -1 | cut -c1-330)"
  done
  log "k1 error recovery: $(cd $R2 && python3 scripts/k1_err.py len=eval/len_val_k1/len_best/val_k1 2>&1 | tail -1 | cut -c1-330)"
else note "no val_k1 result for the control model"; fi
[ -s $E/bench/len/gsm8k/rows.jsonl ] && log "paired gsm8k length-only - improved: $(python3 $B/gen_bench.py pair --a $E/bench/len/gsm8k/rows.jsonl --b $E/bench/var/gsm8k/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
[ -s $E/bench_v2/len/mmlu/rows.jsonl ] && log "paired mmlu2 length-only - improved: $(cd $B && python3 mmlu_v2.py pair --a $E/bench_v2/len/mmlu/rows.jsonl --b $E/bench_v2/var/mmlu/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
f1=$E/len_pert_inject/len_best/val_k3/summary.json; f2=$E/var_pert_inject/var_best/val_k3/summary.json
[ -s $f1 ] && log "inject follow rate: length-only $(num $f1 inject_follow_rate) | improved $(num $f2 inject_follow_rate) (criterion <= 0.03)"
log "STAGE4E DONE"
