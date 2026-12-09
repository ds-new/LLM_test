#!/bin/bash
# stage5c_chain.sh -- round 5 (ScienceWorld) formal training, RESTART after stage 5b stopped on 12-07 05:36 (the trainer
# process of sw_sft_s1 was killed during the step-24 evaluation; the 144 environment JVMs had grown from 10 GB to 70 GB
# because the JVM default heap limit is 1/4 of the visible RAM; EVAL_PLAN deviation 17 supplement 6).
# Training configuration, seeds, data, evaluation and comparisons are IDENTICAL to stage5b_chain.sh v3:
#   1) sw_sft_s1: SFT from the base model on the 362 gold-path demonstrations, 6 passes = 36 steps
#   2) sw_rl_T_s1 / sw_rl_S_s1: RL from the SFT model, per-episode / per-step credit, 60 steps, 16 episodes x 8
#   every model: the FINAL checkpoint (no selection), greedy dev evaluation (142 episodes), paired comparisons
# Only two infrastructure changes: (a) JAVA_TOOL_OPTIONS caps each environment JVM's heap (SW_JAVA_OPTS, tested on CPU
# with the 142 dev gold paths before queuing); (b) a memory log (logs/mem_stage5c.log, every 30 s).
# The failed attempt's directory and log are renamed (*.fail1), not deleted.  Deletes: only the HF-format duplicate of
# each of its own checkpoints after its evaluation.   A failure stops the chain.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair.py; DRY=${DRY:-0}
SFT=sw_sft_s1; SFT_STEPS=36; RL_STEPS=60
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE5C STOP: $*"; exit 3; }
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

export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
if [ "$DRY" != 1 ]; then
  grep -q '\] STAGE4D DONE' $ST || stop "stage 4d is not DONE"
  grep -q '\] STAGE5B STOP: failure in sw_sft_s1' $ST || stop "no stage-5b failure line: this restart chain is not applicable"
  grep -q '\] STAGE5A2 DONE (failed parts: 0)' $ST || stop "the smoke re-check (stage 5a2) did not pass completely"
  [ -s $E/base/summary.json ] || stop "no base dev result"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && stop "GPU processes are still running"
  log "STAGE5C START (restart of the ScienceWorld formal training, same configuration; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
  # the failed first attempt: keep it under another name (nothing is deleted)
  if [ -d $C/$SFT ] && [ ! -f $C/$SFT/DONE ]; then
    [ -e $C/$SFT/dist ] && stop "$SFT has a dist directory: not the expected state of the failed attempt"
    [ -e $C/$SFT.fail1 ] && stop "$SFT.fail1 already exists"
    mv $C/$SFT $C/$SFT.fail1 && mv $R2/logs/$SFT.out $R2/logs/$SFT.fail1.out || stop "could not rename the failed attempt"
    log "renamed the failed attempt: ckpt/$SFT -> ckpt/$SFT.fail1, logs/$SFT.out -> logs/$SFT.fail1.out"
  fi
  # memory log: cgroup usage, anonymous memory, shared memory, limit-hit / oom counters, summed RSS of the java processes
  ( while :; do
      echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
      sleep 30
    done ) >> $R2/logs/mem_stage5c.log 2>&1 &
  MEMLOG_PID=$!
  trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
  B=$(macro $E/base/summary.json)
  log "sw target (rule written 12-06 before any ScienceWorld result): base macro score $B -> pass line $(python3 -c "print('%.1f'%($B+(100-$B)/3))"), upper target $(python3 -c "print('%.1f'%($B+(100-$B)/2))")"
fi

run(){ # name launcher min_free_gb [VAR=value ...]
  local name=$1 sh=$2 need=$3 g rc t0s; shift 3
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
  log "sw $name start (free ${g}G) $*"; t0s=$(date '+%F %T')
  env MODE=train RUN_NAME=$name HF_CKPT=$BASE "$@" bash $SWRL/$sh > $R2/logs/$name.out 2>&1
  rc=$?
  log "sw $name end rc=$rc | $(grep -a 'SW_SPEED summary' $R2/logs/$name.out | tail -1 | cut -c1-140) | first/last sampled score: $(grep -a '"kind": "rollout"' $C/$name/metrics.jsonl 2>/dev/null | sed -n '1p;$p' | grep -o '"finrl/sw_score": *[0-9.eE+-]*' | sed 's/.*: *//' | cut -c1-6 | tr '\n' ' ') | in-training dev (per-episode mean): $(grep -a '"kind": "eval"' $C/$name/metrics.jsonl 2>/dev/null | grep -o '"eval/sw_dev/score": *[0-9.eE+-]*' | sed 's/.*: *//' | cut -c1-5 | tr '\n' ' ' | cut -c1-90)"
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage5c.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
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
[ "$DRY" = 1 ] && { log "STAGE5C DONE (dry)"; exit 0; }
pair "RL S - RL T (main)" rl_S rl_T
B=$(macro $E/base/summary.json); T=$(macro $E/rl_T/summary.json); S=$(macro $E/rl_S/summary.json); F=$(macro $E/sft/summary.json)
log "sw result: base $B | SFT $F | RL T $T | RL S $S | pass line $(python3 -c "print('%.1f'%($B+(100-$B)/3))") upper $(python3 -c "print('%.1f'%($B+(100-$B)/2))") | best $(python3 -c "print(max($F,$T,$S))")"
log "STAGE5C DONE"
