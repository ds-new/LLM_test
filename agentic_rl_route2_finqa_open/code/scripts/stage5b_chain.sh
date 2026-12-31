#!/bin/bash
# stage5b_chain.sh -- round 5 (ScienceWorld, EVAL_PLAN deviation 17 supplement 4): the formal training, started
# automatically after stage 5a if all three smokes passed.
#   1) sw_sft_s1: SFT from the base model on the 362 gold-path demonstrations, 6 passes = 36 steps
#   2) sw_rl_T_s1 / sw_rl_S_s1: RL from the SFT model, per-episode / per-step credit, 60 steps, 16 episodes x 8
#   every model: the FINAL checkpoint (no selection), greedy dev evaluation (142 episodes), paired comparisons
# Only train / dev variations. Deletes: the HF-format duplicate of each of its own checkpoints after the evaluation
# (the torch_dist copy is kept); stage-4 checkpoints only if named in state/STAGE4_DELETE_OK (written after the human
# approves) and stage 4 is DONE.   A failure stops the chain.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair.py; DRY=${DRY:-0}
SFT=sw_sft_s1; SFT_STEPS=36; RL_STEPS=60
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE5B STOP: $*"; exit 3; }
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
sumline(){ python3 -c "
import json
s=json.load(open('$1'))
print(' '.join('%s=%s'%(k,round(s[k],4) if isinstance(s[k],float) else s[k]) for k in ('n','macro_score','macro_success','micro_score','n_infra_fail') if k in s))" 2>&1 | cut -c1-200; }
macro(){ python3 -c "import json;print('%.2f'%json.load(open('$1'))['macro_score'])"; }
pair(){ log "paired sw dev $1: $(python3 $PAIR $E/$2/rows.jsonl $E/$3/rows.jsonl 2>&1 | head -1 | cut -c1-260)"; }
drop_hf(){ # run -> remove the HF-format duplicate of this chain's own checkpoint
  local d
  for d in $C/$1/hf/*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $1/hf/$(basename $d) (HF-format duplicate of a kept ScienceWorld checkpoint, after its evaluation)" | tee -a $CLOG
  done
}
evaluate(){ # name run last_step -> greedy dev evaluation (HF copy if still there, else the torch_dist checkpoint), then drop the HF copy
  local src=$C/$2/hf/iter$3
  [ -s $src/config.json ] || src=$C/$2/dist/iter_$(printf %07d $3)
  if [ ! -s $E/$1/summary.json ]; then
    [ -d $src ] || stop "$2: no checkpoint at step $3"
    wait_gpu || stop "GPUs not free before the evaluation of $1"
    MODELS="$1=$src" bash $SWRL/posteval_sw.sh > $R2/logs/sw_posteval_$1.out 2>&1
    [ -s $E/$1/summary.json ] || stop "dev evaluation of $1 failed (see logs/sw_posteval_$1.out)"
  fi
  log "sw dev $1: $(sumline $E/$1/summary.json)"
  drop_hf $2
}
for f in $SWRL/run_swrl.sh $SWRL/run_swsft.sh $SWRL/posteval_sw.sh $PAIR $R2/data/sw/sw_train.jsonl $R2/data/sw/sw_dev.jsonl $R2/data/sw/sw_sft_tok.jsonl; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW2A.txt MD5_SW2B.txt ) || stop "swrl md5 mismatch"

if [ "$DRY" != 1 ]; then
  AFTER=${AFTER_LINE:?AFTER_LINE = number of lines of main_status.txt when this chain was queued}
  log "STAGE5B WAIT: ScienceWorld formal training queued behind the improved big SFT (stage 4d)"
  n=0
  while :; do
    grep -qE '\] STAGE4D (DONE|STOP)' $ST && break
    sleep 30; n=$((n+1))
    [ $n -gt 5400 ] && stop "timeout (45 h) waiting for stage 4d"
  done
  sleep 20
  grep -q '\] STAGE5A2 DONE (failed parts: 0)' $ST || stop "the smoke re-check (stage 5a2) did not pass completely; formal training not started"
  for s in sw_smoke_T_s1 sw_smoke_S_s1; do
    x=$(grep -a "smoke $s rc=0" $ST | tail -1 | grep -o 'slowdown [0-9.]*' | grep -o '[0-9.]*$')
    [ -n "$x" ] || stop "no SW_SPEED line for $s"
    python3 -c "import sys; sys.exit(0 if float('$x') <= 2.0 else 1)" || stop "$s: sampling slowdown ${x}x is above the 2x criterion"
  done
  grep -q 'deleted sw_smoke_T_s1/dist/iter_' $CLOG || stop "the smoke left no checkpoint: saving at the final step is not confirmed"
  [ -s $E/base/summary.json ] || stop "no base dev result"
  log "STAGE5B START (free $(free_gb)G)"
  # stage-4 checkpoints the human approved for deletion (names in state/STAGE4_DELETE_OK), only after STAGE4 DONE
  if [ -s $R2/state/STAGE4_DELETE_OK ] && grep -q '\] STAGE4 DONE' $ST; then
    for r in $(grep -v '^#' $R2/state/STAGE4_DELETE_OK); do
      case "$r" in finsft_big_k3_s1|finsft_bigrob_k3_s1|finrl_bigrob_seen_SP_k3_s1) ;; *) log "not deleting $r (not on the allowed list)"; continue ;; esac
      [ -f $C/$r/DONE ] || { log "not deleting $r (no DONE marker)"; continue; }
      for d in $C/$r/dist/iter_* $C/$r/hf/*; do
        [ -d "$d" ] && [ ! -L "$d" ] || continue
        rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $r/${d#$C/$r/} ($(head -1 $R2/state/STAGE4_DELETE_OK | cut -c1-120))" | tee -a $CLOG
      done
    done
    log "after the approved stage-4 deletions: free $(free_gb)G"
  fi
  B=$(macro $E/base/summary.json)
  log "sw target (rule written 12-06 before any ScienceWorld result): base macro score $B -> pass line $(python3 -c "print('%.1f'%($B+(100-$B)/3))"), upper target $(python3 -c "print('%.1f'%($B+(100-$B)/2))")"
fi

run(){ # name launcher min_free_gb [VAR=value ...]
  local name=$1 sh=$2 need=$3 g rc; shift 3
  if [ -f $C/$name/DONE ]; then log "skip $name (DONE)"; return 0; fi
  [ -e $C/$name/dist/latest_checkpointed_iteration.txt ] && stop "$name already has a checkpoint"
  g=$(free_gb)
  if [ "$DRY" = 1 ]; then
    log "run $name: $sh $*"
    env DRY=1 MODE=train RUN_NAME=$name HF_CKPT=$BASE "$@" bash $SWRL/$sh 2>&1 | tr ' ' '\n' | grep -A1 -E '^--(num-rollout|save-interval|eval-interval|lr|lr-decay-style|rollout-batch-size|n-samples-per-prompt|ref-ckpt-step|custom-advantage-function-path)$' | grep -v '^--$' | paste - - | tr '\n' ';'; echo
    return 0
  fi
  [ "${g:-0}" -ge $need ] || stop "only ${g} G free before $name (needs $need; waiting for the human)"
  wait_gpu || stop "GPUs not free before $name"
  log "sw $name start (free ${g}G) $*"
  env MODE=train RUN_NAME=$name HF_CKPT=$BASE "$@" bash $SWRL/$sh > $R2/logs/$name.out 2>&1
  rc=$?
  log "sw $name end rc=$rc | $(grep -a 'SW_SPEED summary' $R2/logs/$name.out | tail -1 | cut -c1-140) | first/last sampled score: $(grep -a '"kind": "rollout"' $C/$name/metrics.jsonl 2>/dev/null | sed -n '1p;$p' | grep -o '"finrl/sw_score": *[0-9.eE+-]*' | sed 's/.*: *//' | cut -c1-6 | tr '\n' ' ') | in-training dev (per-episode mean): $(grep -a '"kind": "eval"' $C/$name/metrics.jsonl 2>/dev/null | grep -o '"eval/sw_dev/score": *[0-9.eE+-]*' | sed 's/.*: *//' | cut -c1-5 | tr '\n' ' ' | cut -c1-90)"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
LAST_SFT=$((SFT_STEPS-1)); LAST_RL=$((RL_STEPS-1))
run $SFT run_swsft.sh 18 NUM_ROLLOUT=$SFT_STEPS SAVE_INTERVAL=$SFT_STEPS EVAL_INTERVAL=12 SW_WORKERS=144
if [ "$DRY" != 1 ]; then
  [ -d $C/$SFT/dist/iter_$(printf %07d $LAST_SFT) ] || stop "$SFT: no final checkpoint"
  evaluate sft $SFT $LAST_SFT
  pair "SFT - base" sft base
fi
RLARGS=(INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144)
for arm in T:traj S:step; do
  a=${arm%%:*}; cr=${arm#*:}; name=sw_rl_${a}_s1
  run $name run_swrl.sh 18 "${RLARGS[@]}" CREDIT=$cr "EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"
  [ "$DRY" = 1 ] && continue
  [ -d $C/$name/dist/iter_$(printf %07d $LAST_RL) ] || stop "$name: no final checkpoint"
  evaluate rl_$a $name $LAST_RL
  pair "RL $a - SFT" rl_$a sft
done
[ "$DRY" = 1 ] && { log "STAGE5B DONE (dry)"; exit 0; }
pair "RL S - RL T (main)" rl_S rl_T
B=$(macro $E/base/summary.json); T=$(macro $E/rl_T/summary.json); S=$(macro $E/rl_S/summary.json); F=$(macro $E/sft/summary.json)
log "sw result: base $B | SFT $F | RL T $T | RL S $S | pass line $(python3 -c "print('%.1f'%($B+(100-$B)/3))") upper $(python3 -c "print('%.1f'%($B+(100-$B)/2))") | best $(python3 -c "print(max($F,$T,$S))")"
log "STAGE5B DONE"
