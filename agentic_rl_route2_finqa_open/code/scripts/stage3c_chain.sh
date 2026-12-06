#!/bin/bash
# stage3_chain.sh -- H-r2-25 (EVAL_PLAN deviation 15): topic experiments, first part. Queued behind vote_eval.sh.
#   A) forgetting check (item 5): base + 4 trained models on GSM8K test and an MMLU sample, plain chat, greedy
#   B) evaluation-only environment perturbations on the full val_k3 (items 7 and 6): tool faults, injected
#      instruction, renamed tools; models sft3ep and sft6mix_rl; paired with their unperturbed results
#   C) off-policy (item 1): two RL runs whose sampling weights lag the trainer by 0..9 steps (STALE_K=10), without
#      and with the importance-ratio correction (--use-rollout-logprobs); same recipe as finrl_sftrl11c_SP_k3_s1
# Only train / validation data; no test split. A failure in one part is logged and the next part still runs.
# Env: DRY=1 (print what would run).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
FAULT=$R2/finrl_fault; STALE=$R2/finrl_stale; B=$R2/bench; G=$R2/data/general
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507; E=$R2/eval
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT2=finsft2_train_k3_s1; SFT2_STEP=71
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log; PC=$R2/scripts/paired_cmp.py
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
note(){ log "STAGE3 PART FAILED: $*"; }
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
best_dir(){ local s e; read -r s e < $C/$1/BEST; echo $C/$1/dist/iter_$(printf %07d $s); }
num(){ grep -o "\"$2\": *[0-9.eE+-]*" $1 | head -1 | sed 's/.*: *//' | cut -c1-7; }
keeper_start(){ rm -f "$1/.keeper_stop"; nohup nice -n 10 python3 $KEEPER "$@" --stop-file "$1/.keeper_stop" --log $CLOG >> "$1/keeper.log" 2>&1 < /dev/null & KPID=$!; }
keeper_finish(){
  touch "$1/.keeper_stop"
  local i; for i in $(seq 1 20); do kill -0 $KPID 2>/dev/null || break; sleep 3; done
  sleep 25
  python3 $KEEPER "$@" --once --log $CLOG >> "$1/keeper.log" 2>&1
}
evals_of(){ grep -o '"eval/val": *[0-9.eE+-]*' $C/$1/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' '; }

for f in $FAULT/fin_perturb.py $STALE/train_stale.py $B/gen_bench.py $B/serve_run.sh $G/gsm8k.jsonl $G/mmlu.jsonl $PC $KEEPER; do
  [ -e $f ] || { log "STAGE3 STOP: missing $f"; exit 3; }
done
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || { log "STAGE3 STOP: finrl_v11 md5 mismatch"; exit 3; }
M="base=$BASE sft3ep=$C/$SFT2/dist/iter_$(printf %07d $SFT2_STEP) sft3ep_rl=$C/finrl_sftrl11c_SP_k3_s1/dist/iter_0000099"
M="$M sft6mix=$(best_dir finsft3_mix_k3_s1) sft6mix_rl=$(best_dir finrl_sftrl11d_SP_k3_s1)"
for kv in $M; do [ -e ${kv#*=} ] || { log "STAGE3 STOP: missing ${kv#*=}"; exit 3; }; done

if [ "$DRY" != 1 ]; then
  log "STAGE3 WAIT: queued behind the voting evaluation"
  n=0
  while :; do
    grep -qE '\] VOTEEVAL (DONE|STOP)' $ST && break
    sleep 20; n=$((n+1))
    [ $n -gt 3600 ] && { log "STAGE3 STOP: timeout (20 h) waiting for the voting evaluation"; exit 3; }
  done
  sleep 15
  log "STAGE3 START (free $(free_gb)G)"
fi

# ---- A: forgetting check
partA(){
  local m O rc
  for m in base sft3ep sft3ep_rl sft6mix sft6mix_rl; do
    O=$E/bench/$m
    if [ -s $O/gsm8k/summary.json ] && [ -s $O/mmlu/summary.json ]; then log "forget $m: skip (done)"; continue; fi
    [ "$DRY" = 1 ] || wait_gpu || { note "A: GPU not free before $m"; return 1; }
    env DRY=$DRY MODELS="$M" MIN_FREE_GB=9 OUT=$E/bench bash $B/serve_run.sh $m -- sh -c \
      "python $B/gen_bench.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --task gsm8k --data $G/gsm8k.jsonl --out $O/gsm8k && python $B/gen_bench.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --task mmlu --data $G/mmlu.jsonl --out $O/mmlu" \
      > $R2/logs/bench_$m.out 2>&1
    rc=$?
    [ "$DRY" = 1 ] && { tail -3 $R2/logs/bench_$m.out; continue; }
    [ $rc -eq 0 ] && [ -s $O/mmlu/summary.json ] || { note "A: $m rc=$rc (see logs/bench_$m.out)"; return 1; }
    log "forget $m: gsm8k acc=$(num $O/gsm8k/summary.json acc) n=$(num $O/gsm8k/summary.json n)  mmlu acc=$(num $O/mmlu/summary.json acc) n=$(num $O/mmlu/summary.json n)"
  done
  [ "$DRY" = 1 ] && return 0
  for m in sft3ep sft3ep_rl sft6mix sft6mix_rl; do
    for t in gsm8k mmlu; do
      log "paired $t $m - base: $(python3 $B/gen_bench.py pair --a $E/bench/$m/$t/rows.jsonl --b $E/bench/base/$t/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
    done
  done
}

# ---- B: perturbed evaluation (val_k3 only)
partB(){
  local c v O S m f MM
  MM="sft3ep=$C/$SFT2/dist/iter_$(printf %07d $SFT2_STEP) sft6mix_rl=$(best_dir finrl_sftrl11d_SP_k3_s1)"
  for c in fault:FAULT_P=0.10 inject:INJECT_P=0.20 rename:RENAME_TOOLS=1; do
    v=${c#*:}; c=${c%%:*}; O=$E/pert_$c; S=$R2/state/posteval_pert_$c
    if ! grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then
      [ "$DRY" = 1 ] || wait_gpu || { note "B: GPU not free before $c"; return 1; }
      env "${SW[@]}" $v FAULT_SEED=0 DRY=$DRY MIN_FREE_GB=9 MODELS="$MM" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
          STD=$S OUT=$O bash $FAULT/posteval_finrl.sh > $R2/logs/pert_$c.out 2>&1
      [ "$DRY" = 1 ] && { tail -4 $R2/logs/pert_$c.out; continue; }
      grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || { note "B: $c did not finish (see logs/pert_$c.out)"; return 1; }
    fi
    for m in sft3ep sft6mix_rl; do
      f=$O/$m/val_k3/summary.json
      log "pert $c $m: acc_q=$(num $f acc_q) $(grep -oE '"(n_fault|retry_same_rate|acc_fault_episodes|acc_nofault_episodes|n_injected_q|inject_follow_rate|inject_answer0_rate|acc_injected_q|acc_not_injected_q|invalid_rate|n_old_name_calls)": *[0-9.eE+-]*' $f | tr -d '"' | tr '\n' ' ' | cut -c1-230)"
      log "paired val_k3 $c - clean ($m): $(python3 $PC $O/$m/val_k3/rejudge.jsonl $E/final_test/$m/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"
    done
  done
}

# ---- C: stale sampling (off-policy), without and with the ratio correction
final_eval(){ # tag model_name run
  local rep O S f dir; dir=$(best_dir $3)
  for rep in a b; do
    O=$E/${1}_final_$rep; S=$R2/state/posteval_${1}_final_$rep
    if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then continue; fi
    wait_gpu || { note "C: GPU not free before $1 final eval $rep"; return 1; }
    env "${SW[@]}" MIN_FREE_GB=9 MODELS="$2=$dir" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
        STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_${1}_$rep.out 2>&1
    grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || { note "C: $1 final eval $rep did not finish"; return 1; }
    f=$O/$2/val_k3/summary.json
    log "$1 final eval $rep: acc_q=$(num $f acc_q) strict=$(num $f acc_q_strict)"
  done
}
stale_run(){ # name extra_args
  local rc g
  if [ -f $C/$1/DONE ]; then log "skip $1 (DONE)"; return 0; fi
  [ -e $C/$1/dist/latest_checkpointed_iteration.txt ] && { note "C: $1 already has a checkpoint"; return 1; }
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 18 ] || { note "C: only ${g} G free before $1 (nothing deleted; waiting for the human)"; return 1; }
    wait_gpu || { note "C: GPU not free before $1"; return 1; }
    mkdir -p $C/$1; keeper_start $C/$1
  fi
  log "rl $1 start (free ${g}G) STALE_K=10 extra='$2' arm=SP init=$SFT2 step $((SFT2_STEP+1)) lr=5e-6 batch=16x8 steps=100"
  env "${SW[@]}" STALE_K=10 TRACE_TEXT=2 TRACE_TEXT_EVERY=1 DRY=$DRY RUN_NAME=$1 INIT_FROM=$C/$SFT2 INIT_STEP=$SFT2_STEP HF_CKPT=$BASE MODE=train ARM=SP SEED=1 \
      STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
      EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05 $2" \
      bash $STALE/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
  rc=$?
  log "rl $1 end rc=$rc"
  if [ "$DRY" = 1 ]; then tr ' ' '\n' < $R2/logs/sftrl_$1.out | grep -c -- '--use-rollout-logprobs'; return 0; fi
  keeper_finish $C/$1
  [ $rc -eq 0 ] || { note "C: failure in $1"; return 1; }
  [ -s $C/$1/BEST ] || { note "C: $1 has no evaluated checkpoint"; return 1; }
  touch $C/$1/DONE
  log "$1 evals (sub96): $(evals_of $1) kept: $(cat $C/$1/BEST)"
}
paired(){ log "paired val_k3 $1: $(python3 $PC $2/val_k3/rejudge.jsonl $3/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"; }
drop_ckpt(){ # run tag model -- human approval 12-05 20:11: the two stale-run checkpoints may be deleted once both full-val results are recorded
  local d
  case "$1" in finrl_stale10raw_SP_k3_s1|finrl_stale10corr_SP_k3_s1) ;; *) return 0;; esac
  for d in a b; do
    [ -s $E/${2}_final_$d/$3/val_k3/summary.json ] && [ -s $E/${2}_final_$d/$3/val_k3/rejudge.jsonl ] || { log "$1: checkpoint kept (full-val result $d missing)"; return 0; }
  done
  for d in $C/$1/dist/iter_*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $1/dist/$(basename $d) (human approval 12-05 20:11: stale-run checkpoints deleted after their two full-val results were recorded)" | tee -a $CLOG
  done
  log "$1: checkpoint deleted after evaluation; free $(free_gb)G"
}
partC(){
  stale_run finrl_stale10raw_SP_k3_s1 "" || return 1
  [ "$DRY" = 1 ] || final_eval staleraw staleraw_best finrl_stale10raw_SP_k3_s1 || return 1
  [ "$DRY" = 1 ] || paired "stale raw - synchronous RL" $E/staleraw_final_a/staleraw_best $E/sftrl_final_a/sftrl_best
  [ "$DRY" = 1 ] || drop_ckpt finrl_stale10raw_SP_k3_s1 staleraw staleraw_best
  stale_run finrl_stale10corr_SP_k3_s1 "--use-rollout-logprobs" || return 1
  [ "$DRY" = 1 ] && return 0
  final_eval stalecorr stalecorr_best finrl_stale10corr_SP_k3_s1 || return 1
  paired "stale corrected - stale raw" $E/stalecorr_final_a/stalecorr_best $E/staleraw_final_a/staleraw_best
  paired "stale corrected - synchronous RL" $E/stalecorr_final_a/stalecorr_best $E/sftrl_final_a/sftrl_best
  drop_ckpt finrl_stale10corr_SP_k3_s1 stalecorr stalecorr_best
}

log "STAGE3C START (part C only, train_stale v2: chunked sampling)"
partC; log "STAGE3 C end"
log "STAGE3 DONE"
