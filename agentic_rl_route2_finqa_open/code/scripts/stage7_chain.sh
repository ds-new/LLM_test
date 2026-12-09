#!/bin/bash
# stage7_chain.sh -- round 7 (ScienceWorld; EVAL_PLAN deviation 17 addendum 12, human decision 12-08 07:52):
#   1) sw_sft2_s1 : SFT from the base model on the task-balanced demonstration file with harvested successful RL
#                   episodes (data/sw/sw_sft2_tok.jsonl, built by scripts/sft2_build.sh), 39 steps
#   2) sw_rl4_s1  : RL from sw_sft2_s1, configuration identical to sw_rl3_B_s1 (reward v3, balanced prompt file,
#                   per-episode credit, 60 steps)  -> main comparison RL4 - RL3 B (only the SFT start differs)
#   3) sw_rl4b_s1 : 40 more steps from sw_rl4_s1 step 60 (new cosine cycle, rollout seed 2) -> RL4b - RL4
#   every model: FINAL checkpoint, greedy dev evaluation (the same 142 episodes), paired comparisons on both primary
#   metrics, task-group counts.  Deletes only the HF-format duplicate of each of its own checkpoints after its
#   evaluation.  A failure stops the chain.  No DRY mode on purpose (a dry run leaves run directories behind).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SFT2=sw_sft2_s1; SFT2_STEPS=39; RL=sw_rl4_s1; RL_STEPS=60; RLB=sw_rl4b_s1; RLB_STEPS=40; BAL=$D/sw_train_bal.jsonl; TOK2=$D/sw_sft2_tok.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE7 STOP: $*"; exit 3; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
macro(){ python3 -c "import json;print('%.2f'%json.load(open('$1'))['macro_score'])"; }
msucc(){ python3 -c "import json;print('%.1f'%(100*json.load(open('$1'))['macro_success']))"; }
pair(){ log "paired sw dev $1: $(python3 $PAIR $E/$2/rows.jsonl $E/$3/rows.jsonl 2>&1 | head -1 | cut -c1-420)"; }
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage6.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
for f in $SWRL/run_swrl.sh $SWRL/run_swsft.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $TOK2 $D/sw_dev.jsonl; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW4.txt ) || stop "swrl md5 mismatch (MD5_SW4.txt)"
grep -q SFT2DATA_OK $R2/logs/sft2_build.log || stop "the round-7 SFT data was not built successfully (logs/sft2_build.log)"
rows=$(wc -l < $TOK2); [ "$rows" -ge 760 ] && [ "$rows" -le 780 ] || stop "unexpected number of rows in $TOK2: $rows"
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
for m in sft rl3_A rl3_B; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ -d $C/sw_rl3_B_s1/dist/iter_0000059 ] || stop "sw_rl3_B_s1 checkpoint missing"
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_SFT2=$((SFT2_STEPS-1)); LAST_RL=$((RL_STEPS-1)); LAST_RLB=$((RLB_STEPS-1))
log "STAGE7 START (ScienceWorld round 7: task-balanced SFT data with harvested successes ($rows rows) -> RL as rl3_B -> 40 more steps; OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage7.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
tgroups(){ python3 $TC "$@" 2>&1 | while read -r l; do log "task groups: $(echo "$l" | cut -c1-330)"; done; }

# 1) the new SFT model
run $SFT2 run_swsft.sh 18 TRAIN_DATA=$TOK2 NUM_ROLLOUT=$SFT2_STEPS SAVE_INTERVAL=$SFT2_STEPS EVAL_INTERVAL=13 SW_WORKERS=144
[ -d $C/$SFT2/dist/iter_$(printf %07d $LAST_SFT2) ] || stop "$SFT2: no final checkpoint"
evaluate sft2 $SFT2 $LAST_SFT2
pair "SFT2 - SFT" sft2 sft
tgroups sft,sft2 sft2:sft

# 2) RL from the new SFT model, configuration identical to sw_rl3_B_s1
RLARGS=(TRAIN_DATA=$BAL EVAL_INTERVAL=10 ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=traj SW_REWARD=v3)
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"
run $RL run_swrl.sh 18 INIT_FROM=$C/$SFT2 INIT_STEP=$LAST_SFT2 NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS "${RLARGS[@]}" "$SCHED"
[ -d $C/$RL/dist/iter_$(printf %07d $LAST_RL) ] || stop "$RL: no final checkpoint"
evaluate rl4 $RL $LAST_RL
pair "RL4 - SFT2" rl4 sft2
pair "RL4 - RL3 B (main: the new SFT start, same RL)" rl4 rl3_B
tgroups sft2,rl3_B,rl4 rl4:rl3_B rl4:sft2
log "sw result so far (score / completion %, macro): SFT $(macro $E/sft/summary.json) / $(msucc $E/sft/summary.json) | SFT2 $(macro $E/sft2/summary.json) / $(msucc $E/sft2/summary.json) | RL3 B $(macro $E/rl3_B/summary.json) / $(msucc $E/rl3_B/summary.json) | RL4 $(macro $E/rl4/summary.json) / $(msucc $E/rl4/summary.json)"
log "STAGE7 PART1 DONE"

# 3) 40 more steps from the step-60 checkpoint (new cosine cycle, rollout seed 2)
run $RLB run_swrl.sh 18 INIT_FROM=$C/$RL INIT_STEP=$LAST_RL SEED=2 NUM_ROLLOUT=$RLB_STEPS SAVE_INTERVAL=$RLB_STEPS "${RLARGS[@]}" "$SCHED"
[ -d $C/$RLB/dist/iter_$(printf %07d $LAST_RLB) ] || stop "$RLB: no final checkpoint"
evaluate rl4b $RLB $LAST_RLB
pair "RL4b - RL4 (40 more steps)" rl4b rl4
pair "RL4b - RL3 B" rl4b rl3_B
tgroups rl3_B,rl4,rl4b rl4b:rl4 rl4b:rl3_B
log "sw result (score / completion %, macro): SFT2 $(macro $E/sft2/summary.json) / $(msucc $E/sft2/summary.json) | RL3 B $(macro $E/rl3_B/summary.json) / $(msucc $E/rl3_B/summary.json) | RL4 (60 steps) $(macro $E/rl4/summary.json) / $(msucc $E/rl4/summary.json) | RL4b (100 steps) $(macro $E/rl4b/summary.json) / $(msucc $E/rl4b/summary.json)"
log "STAGE7 DONE"
