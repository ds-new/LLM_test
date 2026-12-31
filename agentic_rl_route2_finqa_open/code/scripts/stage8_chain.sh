#!/bin/bash
# stage8_chain.sh -- round 8 (ScienceWorld; EVAL_PLAN deviation 17 addendum 13, human decision 12-08 16:46 / 16:50):
#   demonstration mixing during RL (sw_generate.py: SW_DEMO_FILE + SW_DEMO_SLOT): in every prompt group that has a
#   gold demonstration, sample 0 of the 8 is the demonstration replayed through the environment.
#   0) sw_smoke_demo2_s1 (after addendum 14: up to two wait1 steps appended to an unfinished replay): 2 steps, same configuration, in-training evaluation; checked; its checkpoint is deleted when it passes
#   1) sw_rl5_s1: RL from sw_sft2_s1 (step 39), configuration identical to sw_rl4_s1, plus demonstration mixing
#   final checkpoint -> greedy dev evaluation (the same 142 episodes) -> paired comparisons RL5 - RL4 (main),
#   RL5 - RL3 B, RL5 - SFT2 -> task-group counts.  Deletes only: the passed smoke's checkpoint and the HF-format
#   duplicate of its own checkpoint after the evaluation.  A failure stops the chain.  No DRY mode on purpose.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SFT2=sw_sft2_s1; LAST_SFT2=38; RL=sw_rl5_s1; RL_STEPS=60; SMOKE=sw_smoke_demo2_s1; BAL=$D/sw_train_bal.jsonl; DEMOS=$D/sw_demos.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE8 STOP: $*"; exit 3; }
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage8.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $DEMOS $D/sw_dev.jsonl $R2/scripts/smoke_demo_check.py; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW5.txt ) || stop "swrl md5 mismatch (MD5_SW5.txt)"
grep -q 'SW_DEMO_SLOT' $SWRL/sw_generate.py || stop "sw_generate.py has no demonstration mixing"
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
[ "$(wc -l < $DEMOS)" = 362 ] || stop "unexpected number of rows in $DEMOS"
[ -f $C/$SFT2/DONE ] && [ -d $C/$SFT2/dist/iter_$(printf %07d $LAST_SFT2) ] || stop "$SFT2: no finished checkpoint"
for m in sft sft2 rl3_B rl4; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
timeout -s KILL 120 /root/arl_env/mamba/envs/slime/bin/python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==2 else 1)" 2>/dev/null || stop "CUDA is not usable on this machine"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_RL=$((RL_STEPS-1))
log "STAGE8 START (ScienceWorld round 8: RL from $SFT2 as rl4, plus demonstration mixing (slot 0 of 8, $DEMOS); OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage8.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT

RLARGS=(INIT_FROM=$C/$SFT2 INIT_STEP=$LAST_SFT2 TRAIN_DATA=$BAL ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=traj SW_REWARD=v3 SW_DEMO_FILE=$DEMOS SW_DEMO_SLOT=0)
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"

# 0) smoke: 2 steps with demonstration mixing, evaluation before training and after step 2
if [ ! -f $C/$SMOKE/DONE ]; then
  [ -e $C/$SMOKE ] && stop "$SMOKE exists without DONE (an earlier smoke failed)"
fi
run $SMOKE run_swrl.sh 18 NUM_ROLLOUT=2 SAVE_INTERVAL=2 EVAL_INTERVAL=2 "${RLARGS[@]}" "$SCHED"
chk=$(python3 $R2/scripts/smoke_demo_check.py $C/$SMOKE 2>&1 | tail -1)
w=$(grep -a -c 'did not complete the task' $R2/logs/$SMOKE.out)
log "smoke $SMOKE check: $chk | replays that fell back to sampling: $w | 'do not add up' errors: $(grep -a -c 'do not add up' $R2/logs/$SMOKE.out) | unknown sid: $(grep -a -c 'unknown sid' $R2/logs/$SMOKE.out)"
case "$chk" in OK*) ;; *) stop "the round-8 smoke did not pass" ;; esac
for d in $C/$SMOKE/dist/iter_* $C/$SMOKE/hf/*; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $SMOKE/${d#$C/$SMOKE/} (checkpoint of a passed ScienceWorld smoke, H-r2-32)" | tee -a $CLOG
done

# 1) the formal run
run $RL run_swrl.sh 18 NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 "${RLARGS[@]}" "$SCHED"
[ -d $C/$RL/dist/iter_$(printf %07d $LAST_RL) ] || stop "$RL: no final checkpoint"
log "$RL: replays that fell back to sampling: $(grep -a -c 'did not complete the task' $R2/logs/$RL.out); demonstrations per step (first / last): $(grep -a '"kind": "rollout"' $C/$RL/metrics.jsonl | sed -n '1p;$p' | grep -o '"finrl/sw_n_demo": *[0-9.]*' | sed 's/.*: *//' | tr '\n' ' ')"
evaluate rl5 $RL $LAST_RL
pair "RL5 - RL4 (main: demonstration mixing, same start and same RL)" rl5 rl4
pair "RL5 - RL3 B" rl5 rl3_B
pair "RL5 - SFT2" rl5 sft2
tgroups sft2,rl3_B,rl4,rl5 rl5:rl4 rl5:rl3_B
log "sw result (score / completion %, macro): SFT2 $(macro $E/sft2/summary.json) / $(msucc $E/sft2/summary.json) | RL3 B $(macro $E/rl3_B/summary.json) / $(msucc $E/rl3_B/summary.json) | RL4 $(macro $E/rl4/summary.json) / $(msucc $E/rl4/summary.json) | RL5 (demo mixing) $(macro $E/rl5/summary.json) / $(msucc $E/rl5/summary.json)"
log "STAGE8 DONE"
