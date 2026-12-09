#!/bin/bash
# stage12_chain.sh -- human decision 12-09 09:00, first item (EVAL_PLAN deviation 17 addendum 18): the round-6 penalty
#   configuration (sw_rl3_B_s1) trained again from sw_sft_s1 for 100 steps with one cosine schedule over the 100 steps.
#   No new code path (pkg7, all switches off), so no smoke.  Starts at once.
#   1) sw_rl8_B100_s1   2) dev evaluation rl8_B100, paired comparisons (main: RL8 B100 - RL3 B).
#   Deletes only: the HF-format duplicate of its own checkpoint after the evaluation.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SFT=sw_sft_s1; LAST_SFT=35; RL=sw_rl8_B100_s1; RL_STEPS=100; UP=$R2/_up/up35; BAL=$D/sw_train_bal.jsonl; DEMOS=$D/sw_demos.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE12 STOP: $*"; exit 3; }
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
evaluate(){ # name run last_step [failure_p [keep]] -> greedy dev evaluation, then drop the HF copy (unless keep)
  local src=$C/$2/hf/iter$3
  [ -s $src/config.json ] || src=$C/$2/dist/iter_$(printf %07d $3)
  if [ ! -s $E/$1/summary.json ]; then
    [ -d $src ] || stop "$2: no checkpoint at step $3"
    wait_gpu || stop "GPUs not free before the evaluation of $1"
    MIN_FREE_GB=10 SW_FAULT_P_EVAL=${4:-0} MODELS="$1=$src" bash $SWRL/posteval_sw.sh > $R2/logs/sw_posteval_$1.out 2>&1
    [ -s $E/$1/summary.json ] || stop "dev evaluation of $1 failed (see logs/sw_posteval_$1.out)"
  fi
  log "sw dev $1: $(sumline $E/$1/summary.json)"
  [ "${5:-}" = keep ] || drop_hf $2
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage12.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
unset SW_DEMO_FILE SW_DEMO_SLOT SW_FAULT_P SW_FAULT_P_EVAL SW_BRANCH
for i in $(seq 1 36); do pgrep -f 'train.py|sglang|sw_server' >/dev/null || break; sleep 5; done
pgrep -f 'train.py|sglang|sw_server' >/dev/null && stop "other training / serving processes are still running"
( cd $R2 && md5sum -c --quiet MD5_SW7.txt ) || stop "swrl/ is not pkg7 (MD5_SW7.txt)"
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $D/sw_dev.jsonl $R2/scripts/sw_fault_stats.py; do
  [ -s $f ] || stop "missing $f"
done
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
[ -f $C/$SFT/DONE ] && [ -d $C/$SFT/dist/iter_$(printf %07d $LAST_SFT) ] || stop "$SFT: no finished checkpoint"
for m in sft rl3_B rl3_Bc rl5 rl6_F rl3_B_f10 rl6_F_f10 rl7_BR; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
timeout -s KILL 120 /root/arl_env/mamba/envs/slime/bin/python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==2 else 1)" 2>/dev/null || stop "CUDA is not usable on this machine"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_RL=$((RL_STEPS-1))
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage12.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"
res(){ echo "$1 $(macro $E/$2/summary.json) / $(msucc $E/$2/summary.json)"; }
log "STAGE12 START (ScienceWorld: round-6 penalty configuration from $SFT, $RL_STEPS steps, one cosine schedule; pkg7 with all switches off; OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
RLARGS=(INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT TRAIN_DATA=$BAL ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=traj SW_REWARD=v3)
run $RL run_swrl.sh 18 NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 "${RLARGS[@]}" "$SCHED"
[ -d $C/$RL/dist/iter_$(printf %07d $LAST_RL) ] || stop "$RL: no final checkpoint"
evaluate rl8_B100 $RL $LAST_RL
pair "RL8 B100 - RL3 B (main: 100 steps against 60)" rl8_B100 rl3_B
pair "RL8 B100 - RL3 Bc (100 steps without / with a learning-rate restart)" rl8_B100 rl3_Bc
pair "RL8 B100 - RL5" rl8_B100 rl5
tgroups rl3_B,rl3_Bc,rl5,rl8_B100 rl8_B100:rl3_B
log "sw result (score / completion %, macro): $(res 'RL3 B' rl3_B) | $(res 'RL3 Bc' rl3_Bc) | $(res RL5 rl5) | $(res 'RL8 B100' rl8_B100)"
log "STAGE12 DONE"
