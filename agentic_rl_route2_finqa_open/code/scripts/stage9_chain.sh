#!/bin/bash
# stage9_chain.sh -- continuation of the round-6 penalty run (ScienceWorld; EVAL_PLAN deviation 17 addendum 15,
#   human decision 12-08 17:31): 40 more RL steps from sw_rl3_B_s1 step 60 (100 in total), configuration identical
#   to sw_rl3_B_s1 (reward v3, balanced file, per-episode credit, NO demonstration mixing), a new cosine cycle
#   5e-6 -> 1e-6 and rollout seed 2 -- the design written for sw_rl4b_s1 (addendum 12), which never ran.
#   Waits for a new "STAGE8 DONE" line after line AFTER_LINE of the status file; a "STAGE8 STOP" ends this job
#   without starting anything (queue on DONE only).
#   final checkpoint -> greedy dev evaluation (the same 142 episodes) -> paired comparisons RL3 Bc - RL3 B (main),
#   RL3 Bc - RL5, RL3 Bc - RL4 -> task-group counts.  Deletes only the HF-format duplicate of its own checkpoint.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SRC=sw_rl3_B_s1; LAST_SRC=59; RLC=sw_rl3_Bc_s1; RLC_STEPS=40; BAL=$D/sw_train_bal.jsonl; DEMOS=$D/sw_demos.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE9 STOP: $*"; exit 3; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
macro(){ python3 -c "import json;print('%.2f'%json.load(open('$1'))['macro_score'])"; }
msucc(){ python3 -c "import json;print('%.1f'%(100*json.load(open('$1'))['macro_success']))"; }
pair(){ log "paired sw dev $1: $(python3 $PAIR $E/$2/rows.jsonl $E/$3/rows.jsonl 2>&1 | head -1 | cut -c1-420)"; }
tgroups(){ python3 $TC "$@" 2>&1 | while read -r l; do log "task groups: $(echo "$l" | cut -c1-330)"; done; }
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
drop_hf(){ # run -> remove the HF-format duplicate of this chain's own checkpoint
  local d
  for d in $C/$1/hf/*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $1/hf/$(basename $d) (HF-format duplicate of a kept ScienceWorld checkpoint, after its evaluation)" | tee -a $CLOG
  done
}
evaluate(){ # name run last_step -> greedy dev evaluation, then drop the HF copy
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage9.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
AFTER_LINE=${AFTER_LINE:?AFTER_LINE = number of lines of the status file when this job was queued}
while :; do
  new=$(tail -n +$((AFTER_LINE+1)) $ST)
  echo "$new" | grep -q '\] STAGE8 DONE' && break
  if echo "$new" | grep -q '\] STAGE8 STOP'; then log "STAGE9 not started: STAGE8 stopped (waiting for the human)"; exit 4; fi
  sleep 30
done
unset SW_DEMO_FILE SW_DEMO_SLOT
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $D/sw_dev.jsonl; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW5.txt ) || stop "swrl md5 mismatch (MD5_SW5.txt)"
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
[ -f $C/$SRC/DONE ] && [ -d $C/$SRC/dist/iter_$(printf %07d $LAST_SRC) ] || stop "$SRC: no finished checkpoint"
for m in sft2 rl3_B rl4 rl5; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
timeout -s KILL 120 /root/arl_env/mamba/envs/slime/bin/python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==2 else 1)" 2>/dev/null || stop "CUDA is not usable on this machine"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_RLC=$((RLC_STEPS-1))
log "STAGE9 START (ScienceWorld: 40 more steps from $SRC step 60, same configuration, no demonstration mixing, new cosine cycle, rollout seed 2; OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage9.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT

RLARGS=(TRAIN_DATA=$BAL EVAL_INTERVAL=10 ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=traj SW_REWARD=v3)
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"
run $RLC run_swrl.sh 18 INIT_FROM=$C/$SRC INIT_STEP=$LAST_SRC SEED=2 NUM_ROLLOUT=$RLC_STEPS SAVE_INTERVAL=$RLC_STEPS "${RLARGS[@]}" "$SCHED"
[ -d $C/$RLC/dist/iter_$(printf %07d $LAST_RLC) ] || stop "$RLC: no final checkpoint"
log "$RLC: demonstrations in training (must be 0): $(grep -a -c '"demo": true' $C/$RLC/trace/trace.jsonl 2>/dev/null); in-training dev before training (the step-60 model; its own run ended at 89.9 / .810): $(grep -a '"kind": "eval"' $C/$RLC/metrics.jsonl | head -1 | python3 -c "import sys,json; d=json.loads(sys.stdin.readline()); print('%.1f / %.3f' % (d['eval/sw_dev/score'], d['eval/sw_dev/success']))" 2>&1 | cut -c1-60)"
evaluate rl3_Bc $RLC $LAST_RLC
pair "RL3 Bc - RL3 B (main: 40 more steps, 100 in total)" rl3_Bc rl3_B
pair "RL3 Bc - RL5" rl3_Bc rl5
pair "RL3 Bc - RL4" rl3_Bc rl4
tgroups rl3_B,rl4,rl5,rl3_Bc rl3_Bc:rl3_B rl3_Bc:rl5
log "sw result (score / completion %, macro): RL3 B (60 steps) $(macro $E/rl3_B/summary.json) / $(msucc $E/rl3_B/summary.json) | RL3 Bc (100 steps) $(macro $E/rl3_Bc/summary.json) / $(msucc $E/rl3_Bc/summary.json) | RL4 $(macro $E/rl4/summary.json) / $(msucc $E/rl4/summary.json) | RL5 $(macro $E/rl5/summary.json) / $(msucc $E/rl5/summary.json)"
log "STAGE9 DONE"
