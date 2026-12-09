#!/bin/bash
# stage4b_chain.sh -- H-r2-27 + H-r2-30 (EVAL_PLAN deviation 16 and its 12-06 09:17 supplement): the robust round 4.
#   0) data: base model's own greedy answers to 533 general instructions (GPU, ~10 min) -> tokenised replay rows;
#      oracle demonstrations with 5% tool faults + retry; mix -> sft_big_rob_mix_k3.jsonl (5,334 rows expected)
#   1) finsft_bigrob_k3_s1: base weights, 2 passes, evaluated on the FULL val_k3 every half pass, best kept
#   2) finrl_bigrob_unseen_SP_k3_s1: RL (finrl_rob, TRAIN_FAULT_P=0.05) on big_rlpart_x4_k3.jsonl (held-out sessions)
#   3) finrl_bigrob_seen_SP_k3_s1:   same on big_rlseen_x4_k3.jsonl (sessions the SFT has seen)
#   extras for each of the three kept models: val_k3 with 10% faults / 20% injected instruction, val_k1, GSM8K, MMLU v2
# RL recipe = finrl_sftrl11c_SP_k3_s1 (SP, lr 5e-6 warmup + cosine, 16 sessions x 8, 100 steps, best of every 10).
# Only train / validation data and general benchmarks; no test split. Nothing is deleted here.
# A failure in data / training / the two-pass val_k3 evaluation stops the chain; a failure in an extra is logged
# (STAGE4 PART FAILED) and the chain goes on.   Queued behind the MMLU rerun.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
ROB=$R2/finrl_rob; FAULT=$R2/finrl_fault; FULL=$R2/finrl_full; B=$R2/bench; G=$R2/data/general
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507; E=$R2/eval
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
BIG=finsft_bigrob_k3_s1; RLU=finrl_bigrob_unseen_SP_k3_s1; RLV=finrl_bigrob_seen_SP_k3_s1
SFTDATA=$D/sft_big_rob_mix_k3.jsonl; VALFULL=$D/val_k3.jsonl
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log; PC=$R2/scripts/paired_cmp.py
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "${STOPTAG:-STAGE4 STOP}: $*"; exit 3; }
note(){ log "STAGE4 PART FAILED: $*"; }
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

for f in $VALFULL $D/big_rlpart_x4_k3.jsonl $D/big_rlseen_x4_k3.jsonl $D/sft_tok_big_short_k3.jsonl $G/replay_cand_1000.jsonl \
         $PC $KEEPER $B/gen_replay.py $B/serve_run.sh $FULL/fin_bigsft.py $FULL/fin_sftfault.py $ROB/run_finrl.sh; do
  [ -s $f ] || stop "missing $f"
done
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
( cd $ROB && md5sum -c --quiet $R2/_up/up20/a/MD5_ROB.txt ) || stop "finrl_rob md5 mismatch"
( cd $FULL && md5sum -c --quiet $R2/_up/up20/b/MD5_FULL.txt ) || stop "finrl_full md5 mismatch"
for d in $E/sft3_final_a/sft3_best $E/sftrl_final_a/sftrl_best $E/sftrl2_final_a/sftrl2_best; do [ -s $d/val_k3/rejudge.jsonl ] || stop "missing $d"; done

if [ "$DRY" != 1 ]; then
  log "STAGE4 WAIT: robust round 4 queued behind the MMLU rerun"
  n=0
  while :; do
    grep -qE '\] MMLU2 (DONE|STOP)' $ST && break
    sleep 20; n=$((n+1))
    [ $n -gt 5400 ] && stop "timeout (30 h) waiting for the MMLU rerun"
  done
  sleep 15
  log "STAGE4 START (robust version; free $(free_gb)G)"
fi

# ---- 0: data
if [ "$DRY" = 1 ]; then
  [ -s $SFTDATA ] && rows=$(wc -l < $SFTDATA) || rows=5334
elif [ -s $SFTDATA ] && grep -q ROBMIX_OK $R2/logs/robmix.log 2>/dev/null; then
  rows=$(wc -l < $SFTDATA); log "data: skip build ($(basename $SFTDATA) exists, rows=$rows)"
else
  if [ ! -s $G/replay_base_533.jsonl ]; then
    wait_gpu || stop "GPUs not free before the replay generation"
    env MODELS="base=$BASE" MIN_FREE_GB=9 OUT=$E/replay_gen bash $B/serve_run.sh base -- sh -c \
      "cd $B && python gen_replay.py run --endpoint \$ENDPOINT --model \$SERVED_MODEL --data $G/replay_cand_1000.jsonl --out $G/replay_base_533.jsonl" > $R2/logs/replay_run.out 2>&1
    [ -s $G/replay_base_533.jsonl ] || stop "replay generation failed (see logs/replay_run.out)"
  fi
  [ "$(wc -l < $G/replay_base_533.jsonl)" = 533 ] || stop "replay file does not have 533 rows"
  ( source /root/arl_env/activate.sh >/dev/null 2>&1; cd $B && nice -n 10 python3 gen_replay.py tok --data $G/replay_base_533.jsonl --model $BASE --out $D/sft_tok_replay_533.jsonl ) > $R2/logs/replay_tok.log 2>&1 \
    || stop "replay tokenisation failed (see logs/replay_tok.log)"
  ( source /root/arl_env/activate.sh >/dev/null 2>&1; cd $FULL && nice -n 10 python3 fin_bigsft.py robmix --data-dir $D --pages $D/pages.jsonl --out-dir $D --model $BASE \
      --replay $D/sft_tok_replay_533.jsonl --fault-p 0.05 ) > $R2/logs/robmix.log 2>&1
  grep -q ROBMIX_OK $R2/logs/robmix.log && [ -s $SFTDATA ] || stop "robmix failed (see logs/robmix.log)"
  rows=$(wc -l < $SFTDATA)
  log "data: rows=$rows $(tr -d '\n' < $D/big_rob_stats.json | cut -c1-600)"
fi
ep=$(( (rows + 63) / 64 )); half=$(( (ep + 1) / 2 )); steps=$(( 4 * half ))

# ---- 1: big SFT (robust mix)
if [ -f $C/$BIG/DONE ]; then log "skip $BIG (DONE)"
else
  [ -e $C/$BIG/dist/latest_checkpointed_iteration.txt ] && stop "$BIG already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" != 1 ]; then
    [ "${g:-0}" -ge 24 ] || stop "only ${g} G free before $BIG (nothing deleted; waiting for the human)"
    wait_gpu || stop "GPUs not free before $BIG"
    mkdir -p $C/$BIG; keeper_start $C/$BIG --drop-hf
  fi
  log "sft $BIG start (free ${g}G) data=$(basename $SFTDATA) rows=$rows steps=$steps eval (full val_k3) / save every $half init=base"
  env "${SW[@]}" DRY=$DRY RUN_NAME=$BIG MODE=train SEED=1 SFT_DATA=$SFTDATA VAL_DATA=$VALFULL \
      NUM_ROLLOUT=$steps SAVE_INTERVAL=$half EVAL_INTERVAL=$half bash $V11/run_finsft.sh > $R2/logs/sft_$BIG.out 2>&1
  rc=$?
  log "sft $BIG end rc=$rc"
  if [ "$DRY" = 1 ]; then
    tr ' ' '\n' < $R2/logs/sft_$BIG.out | grep -A1 -E '^--(prompt-data|eval-prompt-data|num-rollout|save-interval|eval-interval)$' | grep -v '^--$' | paste - - | head -8
  else
    keeper_finish $C/$BIG --drop-hf
    [ $rc -eq 0 ] || stop "failure in $BIG"
    [ -s $C/$BIG/BEST ] || stop "$BIG: no evaluated checkpoint"
    touch $C/$BIG/DONE
    log "$BIG evals (full val_k3): $(evals_of $BIG) kept: $(cat $C/$BIG/BEST)"
  fi
fi
if [ "$DRY" != 1 ]; then
  final_eval bigrob bigrob_best $BIG
  paired "robust big SFT - SFT 6 passes" $E/bigrob_final_a/bigrob_best $E/sft3_final_a/sft3_best
  extras bigrob $BIG
fi

# ---- 1b: control (H-r2-31): the plain big SFT, without the general replay and without the fault demonstrations.
# SFT only. A failure here is logged and the two RL runs still follow.
CTL=finsft_big_k3_s1; CTLDATA=$D/sft_big_short_mix_k3.jsonl
control(){
  local crows cep chalf csteps g rc
  STOPTAG="STAGE4 CONTROL FAILED"
  [ -s $CTLDATA ] || stop "missing $CTLDATA"
  crows=$(wc -l < $CTLDATA); cep=$(( (crows + 63) / 64 )); chalf=$(( (cep + 1) / 2 )); csteps=$(( 4 * chalf ))
  if [ -f $C/$CTL/DONE ]; then log "skip $CTL (DONE)"
  else
    [ -e $C/$CTL/dist/latest_checkpointed_iteration.txt ] && stop "$CTL already has a checkpoint"
    g=$(free_gb)
    if [ "$DRY" != 1 ]; then
      [ "${g:-0}" -ge 24 ] || stop "only ${g} G free before $CTL (nothing deleted)"
      wait_gpu || stop "GPUs not free before $CTL"
      mkdir -p $C/$CTL; keeper_start $C/$CTL --drop-hf
    fi
    log "sft $CTL start (control; free ${g}G) data=$(basename $CTLDATA) rows=$crows steps=$csteps eval (full val_k3) / save every $chalf init=base"
    env "${SW[@]}" DRY=$DRY RUN_NAME=$CTL MODE=train SEED=1 SFT_DATA=$CTLDATA VAL_DATA=$VALFULL \
        NUM_ROLLOUT=$csteps SAVE_INTERVAL=$chalf EVAL_INTERVAL=$chalf bash $V11/run_finsft.sh > $R2/logs/sft_$CTL.out 2>&1
    rc=$?
    log "sft $CTL end rc=$rc"
    if [ "$DRY" = 1 ]; then
      tr ' ' '\n' < $R2/logs/sft_$CTL.out | grep -A1 -E '^--(prompt-data|num-rollout|save-interval|eval-interval)$' | grep -v '^--$' | paste - - | head -6
      return 0
    fi
    keeper_finish $C/$CTL --drop-hf
    [ $rc -eq 0 ] || stop "failure in $CTL"
    [ -s $C/$CTL/BEST ] || stop "$CTL: no evaluated checkpoint"
    touch $C/$CTL/DONE
    log "$CTL evals (full val_k3): $(evals_of $CTL) kept: $(cat $C/$CTL/BEST)"
  fi
  [ "$DRY" = 1 ] && return 0
  final_eval bigsft bigsft_best $CTL
  paired "robust big SFT - plain big SFT" $E/bigrob_final_a/bigrob_best $E/bigsft_final_a/bigsft_best
  paired "plain big SFT - SFT 6 passes" $E/bigsft_final_a/bigsft_best $E/sft3_final_a/sft3_best
  extras bigsft $CTL
  log "paired gsm8k robust - plain: $(python3 $B/gen_bench.py pair --a $E/bench/bigrob/gsm8k/rows.jsonl --b $E/bench/bigsft/gsm8k/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
  log "paired mmlu2 robust - plain: $(cd $B && python3 mmlu_v2.py pair --a $E/bench_v2/bigrob/mmlu/rows.jsonl --b $E/bench_v2/bigsft/mmlu/rows.jsonl 2>&1 | head -1 | cut -c1-200)"
  log "paired val_k3 fault robust - plain: $(python3 $PC $E/bigrob_pert_fault/bigrob_best/val_k3/rejudge.jsonl $E/bigsft_pert_fault/bigsft_best/val_k3/rejudge.jsonl $D/val_k3_sub96.jsonl 2>&1 | head -1 | cut -c1-200)"
  log "STAGE4 CONTROL end"
}
( control ) || note "control arm (plain big SFT) did not complete; the RL runs follow"

# ---- 2, 3: RL with 5% tool faults, on the held-out sessions / on seen sessions
rl_run(){ # name train_data
  local rc g s e
  if [ -f $C/$1/DONE ]; then log "skip $1 (DONE)"; return 0; fi
  [ -e $C/$1/dist/latest_checkpointed_iteration.txt ] && stop "$1 already has a checkpoint"
  g=$(free_gb); s=0
  if [ "$DRY" != 1 ]; then
    read -r s e < $C/$BIG/BEST
    [ "${g:-0}" -ge 18 ] || stop "only ${g} G free before $1 (nothing deleted; waiting for the human)"
    wait_gpu || stop "GPUs not free before $1"
    mkdir -p $C/$1; keeper_start $C/$1
  fi
  log "rl $1 start (free ${g}G) arm=SP train=$(basename $2) TRAIN_FAULT_P=0.05 init=$BIG step $((s+1)) lr=5e-6 batch=16x8 steps=100 eval=full val_k3"
  if [ "$DRY" = 1 ]; then
    env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 DRY=1 RUN_NAME=$1 HF_CKPT=$BASE MODE=train ARM=SP SEED=1 TRAIN_DATA=$2 VAL_DATA=$VALFULL \
        STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
        TRAIN_FAULT_P=0.05 TRAIN_FAULT_SEED=0 \
        EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" bash $ROB/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
    grep -o 'big_rl[a-z]*_x4_k3\.jsonl\|val_k3[_a-z0-9]*\.jsonl\|TRAIN_FAULT_P=[0-9.]*\|finrl_rob/fin_[a-z_]*\.py' $R2/logs/sftrl_$1.out | sort | uniq -c
    return 0
  fi
  env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 RUN_NAME=$1 INIT_FROM=$C/$BIG INIT_STEP=$s HF_CKPT=$BASE MODE=train ARM=SP SEED=1 \
      TRAIN_DATA=$2 VAL_DATA=$VALFULL TRAIN_FAULT_P=0.05 TRAIN_FAULT_SEED=0 \
      STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
      EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" \
      bash $ROB/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
  rc=$?
  log "rl $1 end rc=$rc"
  keeper_finish $C/$1
  [ $rc -eq 0 ] || stop "failure in $1"
  [ -s $C/$1/BEST ] || stop "$1: no evaluated checkpoint"
  touch $C/$1/DONE
  log "$1 evals (full val_k3): $(evals_of $1) kept: $(cat $C/$1/BEST)"
}
rl_run $RLU $D/big_rlpart_x4_k3.jsonl
if [ "$DRY" != 1 ]; then
  final_eval bigrobu bigrobu_best $RLU
  paired "RL on held-out - robust big SFT" $E/bigrobu_final_a/bigrobu_best $E/bigrob_final_a/bigrob_best
fi
rl_run $RLV $D/big_rlseen_x4_k3.jsonl
[ "$DRY" = 1 ] && { log "STAGE4 DONE (dry)"; exit 0; }
final_eval bigrobv bigrobv_best $RLV
paired "RL on seen - robust big SFT" $E/bigrobv_final_a/bigrobv_best $E/bigrob_final_a/bigrob_best
paired "RL on held-out - RL on seen (main)" $E/bigrobu_final_a/bigrobu_best $E/bigrobv_final_a/bigrobv_best
paired "RL on held-out - SFT 3 passes + RL" $E/bigrobu_final_a/bigrobu_best $E/sftrl_final_a/sftrl_best
paired "RL on held-out - final model" $E/bigrobu_final_a/bigrobu_best $E/sftrl2_final_a/sftrl2_best
extras bigrobu $RLU
extras bigrobv $RLV
log "STAGE4 DONE"
