#!/bin/bash
# round2_chain.sh -- H-r2-23 (EVAL_PLAN deviation 13): three follow-up experiments after the test_k3 evaluation,
# compared on the validation split, then one use of the still unused test_k1 split. Queued behind test_chain.sh.
#   0) delete the models the human approved for deletion once their test results exist (4 pure-RL step-50 models,
#      the 2-pass SFT model)
#   1) control SFT finsft3c_oracle_k3_s1: SFT2 weights + 3 more passes over the oracle demonstrations only
#   2) full-reasoning SFT finsft_full_k3_s1: base weights, 3 passes over sft_tok_full_k3.jsonl (only when the file
#      has its READY marker; tried again at the end if it was not ready)
#   3) credit assignment after SFT: T and S arms from the SFT2 weights, same recipe as the SP run finrl_sftrl11c_SP
#   4) test_k1 once for every kept model (posteval TEST_LOCK)
# Every run keeps its best checkpoint by in-training evaluation and is evaluated twice on the full val_k3.
# First failure stops the chain.   Env: DRY=1 (print the train commands only).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507; E=$R2/eval
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
SFT2=finsft2_train_k3_s1; SFT2_STEP=71
CTRL=finsft3c_oracle_k3_s1; FULL=finsft_full_k3_s1; RLT=finrl_sftrl11c_T_k3_s1; RLS=finrl_sftrl11c_S_k3_s1
FULLDATA=$D/sft_tok_full_k3.jsonl
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log; PC=$R2/scripts/paired_cmp.py
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "ROUND2 STOP: $*"; exit 3; }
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
keeper_start(){ rm -f "$1/.keeper_stop"; nohup nice -n 10 python3 $KEEPER "$@" --stop-file "$1/.keeper_stop" --log $CLOG >> "$1/keeper.log" 2>&1 < /dev/null & KPID=$!; }
keeper_finish(){
  touch "$1/.keeper_stop"
  local i; for i in $(seq 1 20); do kill -0 $KPID 2>/dev/null || break; sleep 3; done
  sleep 25
  python3 $KEEPER "$@" --once --log $CLOG >> "$1/keeper.log" 2>&1
}
evals_of(){ grep -o '"eval/val": *[0-9.eE+-]*' $C/$1/metrics_all.jsonl | sed 's/.*: *//' | tr '\n' ' '; }
best_dir(){ local s e; read -r s e < $C/$1/BEST; echo $C/$1/dist/iter_$(printf %07d $s); }
final_eval(){ # tag model_name run  -> the kept checkpoint twice on the full val_k3
  local rep O S f dir; dir=$(best_dir $3)
  for rep in a b; do
    O=$E/${1}_final_$rep; S=$R2/state/posteval_${1}_final_$rep
    if grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null; then log "$1 final eval $rep: skip (done)"; continue; fi
    wait_gpu || stop "GPUs not free before $1 final eval $rep"
    env "${SW[@]}" MIN_FREE_GB=9 MODELS="$2=$dir" TASKS_DEV="val_k3" TASKS_TEST="" SKIP_TEST=1 \
        STD=$S OUT=$O bash $V11/posteval_finrl.sh > $R2/logs/final_${1}_$rep.out 2>&1
    grep -q POSTEVAL_DONE $S/status.txt 2>/dev/null || stop "$1 final eval $rep did not finish"
    f=$O/$2/val_k3/summary.json
    log "$1 final eval $rep: acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//') strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//')"
  done
}
paired(){ # label A_dir B_dir (posteval model dirs holding val_k3/rejudge.jsonl)
  log "paired val_k3 $1: $(python3 $PC $2/val_k3/rejudge.jsonl $3/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"
}
sft_run(){ # name data steps interval ref_load ref_step   (ref_load empty = base weights)
  local rc g
  if [ -f $C/$1/DONE ]; then log "skip $1 (DONE)"; return 0; fi
  [ -e $C/$1/dist/latest_checkpointed_iteration.txt ] && stop "$1 already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 24 ] || stop "only ${g} G free before $1"
    wait_gpu || stop "GPUs not free before $1"
    mkdir -p $C/$1; keeper_start $C/$1 --drop-hf
  fi
  log "sft $1 start (free ${g}G) data=$(basename $2) steps=$3 eval/save every $4 init=${5:-base}${6:+ step $(( $6 + 1 ))}"
  if [ -n "$5" ]; then
    env "${SW[@]}" DRY=$DRY RUN_NAME=$1 MODE=train SEED=1 SFT_DATA=$2 REF_LOAD=$5 EXTRA_ARGS="--ref-ckpt-step $6" \
        NUM_ROLLOUT=$3 SAVE_INTERVAL=$4 EVAL_INTERVAL=$4 bash $V11/run_finsft.sh > $R2/logs/sft_$1.out 2>&1
  else
    env "${SW[@]}" DRY=$DRY RUN_NAME=$1 MODE=train SEED=1 SFT_DATA=$2 \
        NUM_ROLLOUT=$3 SAVE_INTERVAL=$4 EVAL_INTERVAL=$4 bash $V11/run_finsft.sh > $R2/logs/sft_$1.out 2>&1
  fi
  rc=$?
  log "sft $1 end rc=$rc"
  if [ "$DRY" = 1 ]; then tr ' ' '\n' < $R2/logs/sft_$1.out | grep -A1 -E '^--(ref-load|ref-ckpt-step|prompt-data|num-rollout|save-interval)$' | grep -v '^--$' | paste - - ; return 0; fi
  keeper_finish $C/$1 --drop-hf
  [ $rc -eq 0 ] || stop "failure in $1"
  [ -s $C/$1/BEST ] || stop "$1: no evaluated checkpoint"
  touch $C/$1/DONE
  log "$1 evals (sub96): $(evals_of $1) kept: $(cat $C/$1/BEST)"
}
rl_run(){ # name arm   (same recipe as finrl_sftrl11c_SP_k3_s1, only the arm differs)
  local rc g
  if [ -f $C/$1/DONE ]; then log "skip $1 (DONE)"; return 0; fi
  [ -e $C/$1/dist/latest_checkpointed_iteration.txt ] && stop "$1 already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 18 ] || stop "only ${g} G free before $1"
    wait_gpu || stop "GPUs not free before $1"
    mkdir -p $C/$1; keeper_start $C/$1
  fi
  log "rl $1 start (free ${g}G) arm=$2 init=$SFT2 step $((SFT2_STEP+1)) lr=5e-6 (warmup 5%, cosine to 1e-6) batch=16x8 steps=100"
  env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 DRY=$DRY RUN_NAME=$1 INIT_FROM=$C/$SFT2 INIT_STEP=$SFT2_STEP HF_CKPT=$BASE MODE=train ARM=$2 SEED=1 \
      STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
      EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" \
      bash $V11/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
  rc=$?
  log "rl $1 end rc=$rc"
  if [ "$DRY" = 1 ]; then grep -E '^finrl_(credit|proc_scale|proc_form|step_baseline|adv_norm)' $C/$1/finrl_config.yaml | tr '\n' ' '; echo; return 0; fi
  keeper_finish $C/$1
  [ $rc -eq 0 ] || stop "failure in $1"
  [ -s $C/$1/BEST ] || stop "$1: no evaluated checkpoint"
  touch $C/$1/DONE
  log "$1 evals (sub96): $(evals_of $1) kept: $(cat $C/$1/BEST)"
}
full_stage(){ # full-reasoning SFT from the base weights; returns 1 when the data are not ready
  [ -f $C/$FULL/SKIPPED_FINAL ] && return 0
  if [ ! -f ${FULLDATA%.jsonl}.READY ] || [ ! -s $FULLDATA ]; then return 1; fi
  local rows ep; rows=$(wc -l < $FULLDATA); ep=$(( (rows + 63) / 64 ))
  sft_run $FULL $FULLDATA $((3*ep)) $ep "" ""
  [ "$DRY" = 1 ] && return 0
  final_eval sftfull sftfull_best $FULL
  paired "full-reasoning SFT - SFT 3 passes" $E/sftfull_final_a/sftfull_best $E/sft2_final_a/sft2_best
  return 0
}

( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
[ "$(md5sum < $V11/run_finsft.sh | cut -c1-32)" = 826b9801a76695ec4d5f9c2281eb50b9 ] || stop "run_finsft.sh md5 mismatch"
[ -f $KEEPER ] && [ -f $PC ] || stop "missing keeper / paired_cmp"
[ -d $C/$SFT2/dist/iter_$(printf %07d $SFT2_STEP) ] || stop "missing the SFT2 checkpoint"
if [ "$DRY" != 1 ]; then
  log "ROUND2 WAIT: queued behind the test chain"
  n=0
  while :; do
    grep -q '\] TESTCHAIN DONE' $ST && break
    grep -qE '\] (SFT3CHAIN|RL4CHAIN|TESTCHAIN) STOP' $ST && stop "an earlier stage stopped with a failure; round 2 not started"
    sleep 20; n=$((n+1))
    [ $n -gt 1800 ] && stop "timeout (10 h) waiting for the test chain"
  done
  sleep 15
  log "ROUND2 START"
  # ---- 0: deletions approved by the human on 12-05 (only models whose test_k3 result exists)
  [ -e $E/final_test/test/TEST_DONE ] || stop "no TEST_DONE; nothing deleted, round 2 not started"
  for pair in rl_T_s1:finrl_train_T_k3_s1/dist/iter_0000049 rl_S_s1:finrl_train_S_k3_s1/dist/iter_0000049 \
              rl_S_s2:finrl_train_S_k3_s2/dist/iter_0000049 rl_SP_s2:finrl_train_SP_k3_s2/dist/iter_0000049 \
              sft2ep:finsft_train_k3_s1/dist/iter_0000045 sft2ep:finsft_train_k3_s1/hf/iter45; do
    m=${pair%%:*}; d=$C/${pair#*:}
    [ -s $E/final_test/$m/test_k3/summary.json ] && [ -e $E/final_test/$m/test_k3/DONE ] || stop "no test result for $m; $d not deleted"
    if [ -d $d ] && [ ! -L $d ]; then
      rm -rf -- $d && echo "[$(date '+%F %T')] deleted ${pair#*:} (human decision 12-05 14:3x: free disk for round 2, after its test_k3 result was recorded as $m)" | tee -a $CLOG
    fi
  done
  log "deletions done; free $(free_gb)G"
fi

# ---- 1: control SFT (oracle demonstrations only, 3 more passes from the SFT2 weights)
sft_run $CTRL $D/sft_tok_k3.jsonl 72 24 $C/$SFT2/dist $SFT2_STEP
if [ "$DRY" != 1 ]; then
  awk -v a="$(evals_of $CTRL | cut -d' ' -f1)" 'BEGIN{exit !(a+0 >= 0.45)}' || stop "$CTRL: evaluation before training below 0.45 (initial weights not loaded?)"
  final_eval sft3c sft3c_best $CTRL
  paired "mixed-data SFT (SFT3) - control" $E/sft3_final_a/sft3_best $E/sft3c_final_a/sft3c_best
  paired "control - SFT 3 passes" $E/sft3c_final_a/sft3c_best $E/sft2_final_a/sft2_best
fi

# ---- 2: full-reasoning SFT (if its data are ready now; otherwise tried again after stage 3)
FULL_DONE=0
if [ "$DRY" = 1 ]; then log "full-reasoning stage: data ready = $([ -f ${FULLDATA%.jsonl}.READY ] && echo yes || echo no)"
elif full_stage; then FULL_DONE=1; else log "ROUND2 NOTE: full-reasoning demonstrations not ready yet; stage postponed"; fi

# ---- 3: credit assignment after SFT (T and S; SP = the existing finrl_sftrl11c_SP_k3_s1)
rl_run $RLT T
[ "$DRY" = 1 ] || final_eval sftrlT sftrlT_best $RLT
rl_run $RLS S
if [ "$DRY" != 1 ]; then
  final_eval sftrlS sftrlS_best $RLS
  paired "S - T (after SFT)" $E/sftrlS_final_a/sftrlS_best $E/sftrlT_final_a/sftrlT_best
  paired "SP - S (after SFT)" $E/sftrl_final_a/sftrl_best $E/sftrlS_final_a/sftrlS_best
  paired "SP - T (after SFT)" $E/sftrl_final_a/sftrl_best $E/sftrlT_final_a/sftrlT_best
fi
[ "$DRY" = 1 ] && { log "ROUND2 DONE (dry)"; exit 0; }
if [ $FULL_DONE = 0 ]; then full_stage && FULL_DONE=1 || log "ROUND2 NOTE: full-reasoning demonstrations still not ready; stage skipped"; fi

# ---- 4: test_k1, once, every kept model
OUT=$E/final_test_k1
if [ -e $OUT/test/TEST_DONE ]; then log "test_k1: already evaluated; skipped"
else
  M="sft3ep=$C/$SFT2/dist/iter_$(printf %07d $SFT2_STEP) sft3ep_rl=$C/finrl_sftrl11c_SP_k3_s1/dist/iter_0000099"
  M="$M sft6mix=$(best_dir finsft3_mix_k3_s1) sft6mix_rl=$(best_dir finrl_sftrl11d_SP_k3_s1) sft3c=$(best_dir $CTRL)"
  M="$M sftrl_T=$(best_dir $RLT) sftrl_S=$(best_dir $RLS)"
  [ $FULL_DONE = 1 ] && M="$M sftfull=$(best_dir $FULL)"
  for kv in $M; do [ -d ${kv#*=} ] || stop "test_k1: missing ${kv#*=}"; done
  log "test_k1 start models: $(echo $M | tr ' ' '\n' | cut -d= -f1 | tr '\n' ' ')"
  env "${SW[@]}" MIN_FREE_GB=9 MODELS="$M" TASKS_DEV="val_k1" TASKS_TEST="test_k1" SKIP_TEST=0 BASE="" \
      STD=$R2/state/posteval_final_test_k1 OUT=$OUT bash $V11/posteval_finrl.sh > $R2/logs/final_test_k1.out 2>&1
  log "posteval (val_k1 + test_k1) end rc=$?"
  [ -e $OUT/test/TEST_DONE ] || stop "test_k1 phase did not finish"
  for m in $(echo $M | tr ' ' '\n' | cut -d= -f1); do
    line="$m"
    for t in val_k1 test_k1; do
      f=$OUT/$m/$t/summary.json
      line="$line  $t acc_q=$(grep -o '"acc_q": *[0-9.]*' $f | head -1 | sed 's/.*: *//' | cut -c1-6) strict=$(grep -o '"acc_q_strict": *[0-9.]*' $f | head -1 | sed 's/.*: *//' | cut -c1-6)"
    done
    log "result $line"
  done
  for p in sft3ep_rl:sft3ep sft6mix:sft3c sft3c:sft3ep sftrl_S:sftrl_T sft3ep_rl:sftrl_S sft3ep_rl:sftrl_T sft6mix_rl:sft3ep_rl; do
    a=${p%:*}; b=${p#*:}
    log "paired test_k1 $a - $b: $(python3 $PC $OUT/$a/test_k1/rejudge.jsonl $OUT/$b/test_k1/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
  done
  [ $FULL_DONE = 1 ] && log "paired test_k1 sftfull - sft3ep: $(python3 $PC $OUT/sftfull/test_k1/rejudge.jsonl $OUT/sft3ep/test_k1/rejudge.jsonl 2>&1 | head -1 | cut -c1-200)"
fi
log "ROUND2 DONE"
