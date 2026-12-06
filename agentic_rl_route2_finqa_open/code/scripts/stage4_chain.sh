#!/bin/bash
# stage4_chain.sh -- H-r2-27 (EVAL_PLAN deviation 16): big SFT without the held-out sessions, then RL on the held-out
# sessions, with a control RL on the same number of sessions the SFT has seen. Queued behind stage3_chain.sh.
#   1) finsft_big_k3_s1: base weights, 2 passes over sft_big_short_mix_k3.jsonl (thought style = short, by the rule of
#      deviation 16: full-reasoning SFT - SFT 3 passes = -11.1 points on the full val_k3), evaluated on the FULL val_k3
#      every half pass, best checkpoint kept
#   2) finrl_big_unseen_SP_k3_s1: RL from the big SFT on big_rlpart_x4_k3.jsonl (held-out sessions, 4 groupings)
#   3) finrl_big_seen_SP_k3_s1:   same, on big_rlseen_x4_k3.jsonl (sessions the SFT has seen)
# RL recipe = finrl_sftrl11c_SP_k3_s1 (SP, lr 5e-6 warmup + cosine, 16 sessions x 8, 100 steps, best of every 10).
# Only train / validation data. Nothing is deleted here. First failure stops the chain.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; V11=$R2/finrl_v11
D=$R2/data/finqa_open; BASE=$ARL/models/Qwen3-4B-Instruct-2507; E=$R2/eval
SW=(RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1)
BIG=finsft_big_k3_s1; RLU=finrl_big_unseen_SP_k3_s1; RLV=finrl_big_seen_SP_k3_s1
SFTDATA=$D/sft_big_short_mix_k3.jsonl; VALFULL=$D/val_k3.jsonl
KEEPER=$R2/scripts/ckpt_keeper.py; CLOG=$R2/logs/cleanup.log; PC=$R2/scripts/paired_cmp.py
DRY=${DRY:-0}
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE4 STOP: $*"; exit 3; }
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

for f in $SFTDATA $VALFULL $D/big_rlpart_x4_k3.jsonl $D/big_rlseen_x4_k3.jsonl $PC $KEEPER; do [ -s $f ] || stop "missing $f"; done
grep -q '^CHECK_OK' $R2/logs/bigsft_build.log || stop "the big SFT data build has no CHECK_OK"
( cd $V11 && md5sum -c --quiet MD5_V11.txt ) || stop "finrl_v11 md5 mismatch"
for d in $E/sft3_final_a/sft3_best $E/sftrl_final_a/sftrl_best $E/sftrl2_final_a/sftrl2_best; do [ -s $d/val_k3/rejudge.jsonl ] || stop "missing $d"; done
rows=$(wc -l < $SFTDATA); ep=$(( (rows + 63) / 64 )); half=$(( (ep + 1) / 2 )); steps=$(( 4 * half ))

if [ "$DRY" != 1 ]; then
  log "STAGE4 WAIT: queued behind stage 3"
  n=0
  while :; do
    grep -qE '\] STAGE3 (DONE|STOP)' $ST && break
    sleep 20; n=$((n+1))
    [ $n -gt 5400 ] && stop "timeout (30 h) waiting for stage 3"
  done
  sleep 15
  log "STAGE4 START (free $(free_gb)G) big SFT rows=$rows steps=$steps eval/save every $half"
fi

# ---- 1: big SFT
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
    grep -o 'val_k3[_a-z0-9]*\.jsonl' $R2/logs/sft_$BIG.out | sort | uniq -c
  else
    keeper_finish $C/$BIG --drop-hf
    [ $rc -eq 0 ] || stop "failure in $BIG"
    [ -s $C/$BIG/BEST ] || stop "$BIG: no evaluated checkpoint"
    touch $C/$BIG/DONE
    log "$BIG evals (full val_k3): $(evals_of $BIG) kept: $(cat $C/$BIG/BEST)"
  fi
fi
if [ "$DRY" != 1 ]; then
  final_eval bigsft bigsft_best $BIG
  paired "big SFT - SFT 6 passes" $E/bigsft_final_a/bigsft_best $E/sft3_final_a/sft3_best
fi

# ---- 2, 3: RL on the held-out sessions / on seen sessions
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
  log "rl $1 start (free ${g}G) arm=SP train=$(basename $2) init=$BIG step $((s+1)) lr=5e-6 batch=16x8 steps=100 eval=full val_k3"
  if [ "$DRY" = 1 ]; then
    env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 DRY=1 RUN_NAME=$1 HF_CKPT=$BASE MODE=train ARM=SP SEED=1 TRAIN_DATA=$2 VAL_DATA=$VALFULL \
        STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
        EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" bash $V11/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
    grep -o 'big_rl[a-z]*_x4_k3\.jsonl\|val_k3[_a-z0-9]*\.jsonl' $R2/logs/sftrl_$1.out | sort | uniq -c
    return 0
  fi
  env "${SW[@]}" TRACE_TEXT=2 TRACE_TEXT_EVERY=1 RUN_NAME=$1 INIT_FROM=$C/$BIG INIT_STEP=$s HF_CKPT=$BASE MODE=train ARM=SP SEED=1 \
      TRAIN_DATA=$2 VAL_DATA=$VALFULL \
      STEP_BASELINE=phase COST_UNIT=0.0126 LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
      EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" \
      bash $V11/run_finrl.sh > $R2/logs/sftrl_$1.out 2>&1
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
  final_eval bigrlu bigrlu_best $RLU
  paired "RL on held-out - big SFT" $E/bigrlu_final_a/bigrlu_best $E/bigsft_final_a/bigsft_best
fi
rl_run $RLV $D/big_rlseen_x4_k3.jsonl
[ "$DRY" = 1 ] && { log "STAGE4 DONE (dry)"; exit 0; }
final_eval bigrlv bigrlv_best $RLV
paired "RL on seen - big SFT" $E/bigrlv_final_a/bigrlv_best $E/bigsft_final_a/bigsft_best
paired "RL on held-out - RL on seen (main)" $E/bigrlu_final_a/bigrlu_best $E/bigrlv_final_a/bigrlv_best
paired "RL on held-out - SFT 3 passes + RL" $E/bigrlu_final_a/bigrlu_best $E/sftrl_final_a/sftrl_best
paired "RL on held-out - final model" $E/bigrlu_final_a/bigrlu_best $E/sftrl2_final_a/sftrl2_best
log "STAGE4 DONE"
