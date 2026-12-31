#!/bin/bash
# stage10_chain.sh -- experiment 1 of human decision 12-08 21:24 (EVAL_PLAN deviation 17 addendum 16): spurious
#   failures in training.  With probability 0.10 an act step is not sent to the simulator and the model reads an error
#   message (sw_env.py pkg6; off by default).  Waits for a new "STAGE9 DONE" after line AFTER_LINE (a "STAGE9 STOP"
#   ends this job without starting anything), installs the pkg6 files from _up/up33 (nothing else is running then),
#   0) dev evaluation WITH failures of the two existing best models (rl3_B_f10, rl5_f10)
#   1) sw_smoke_fault_s1: 2 steps, checked, its checkpoint deleted when it passes
#   2) sw_rl6_F_s1: RL from sw_sft_s1 exactly as sw_rl3_B_s1, plus SW_FAULT_P=0.10 in training rollouts
#   3) dev evaluation of the new model without (rl6_F) and with failures (rl6_F_f10); paired comparisons; recovery
#      statistics.  Deletes only: the passed smoke's checkpoint and HF-format duplicates after an evaluation.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SFT=sw_sft_s1; LAST_SFT=35; RL=sw_rl6_F_s1; RL_STEPS=60; SMOKE=sw_smoke_fault_s1; FP=0.10; UP=$R2/_up/up33; BAL=$D/sw_train_bal.jsonl; DEMOS=$D/sw_demos.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE10 STOP: $*"; exit 3; }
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage9.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
AFTER_LINE=${AFTER_LINE:?AFTER_LINE = number of lines of the status file when this job was queued}
while :; do
  new=$(tail -n +$((AFTER_LINE+1)) $ST)
  echo "$new" | grep -q '\] STAGE9 DONE' && break
  if echo "$new" | grep -q '\] STAGE9 STOP'; then log "STAGE10 not started: STAGE9 stopped (waiting for the human)"; exit 4; fi
  sleep 30
done
unset SW_DEMO_FILE SW_DEMO_SLOT SW_FAULT_P SW_FAULT_P_EVAL
for i in $(seq 1 36); do pgrep -f 'train.py|sglang|sw_server' >/dev/null || break; sleep 5; done
pgrep -f 'train.py|sglang|sw_server' >/dev/null && stop "other training / serving processes are still running"
# install pkg6 (spurious failures; identical behaviour when the switches are off)
for f in sw_env.py sw_generate.py sw_eval.py sw_rewards.py; do
  [ -s $UP/$f ] || stop "missing $UP/$f"
  [ -e $UP/$f.pkg5.bak ] || cp $SWRL/$f $UP/$f.pkg5.bak
  cp $UP/$f $SWRL/$f
done
cp $UP/sw_fault_stats.py $UP/smoke_fault_check.py $R2/scripts/
[ "$(md5sum < $SWRL/sw_env.py | cut -c1-32)" = d232ecb585811512ad8b8b71cb117bc5 ] || stop "md5 of sw_env.py"
[ "$(md5sum < $SWRL/sw_generate.py | cut -c1-32)" = f45e2db8a8a1b336e1b84370f0ae895a ] || stop "md5 of sw_generate.py"
[ "$(md5sum < $SWRL/sw_eval.py | cut -c1-32)" = 6be9de39fcc30daeae4ecbc4f3ddf193 ] || stop "md5 of sw_eval.py"
[ "$(md5sum < $SWRL/sw_rewards.py | cut -c1-32)" = e06abd6bf3dfdd2663ae62554fda6f82 ] || stop "md5 of sw_rewards.py"
[ "$(md5sum < $R2/scripts/sw_fault_stats.py | cut -c1-32)" = acc06a8312b774d756dc96a95d488ae1 ] || stop "md5 of sw_fault_stats.py"
[ "$(md5sum < $R2/scripts/smoke_fault_check.py | cut -c1-32)" = 720b1c8ef33bb4fcc8fc577bd162d7b5 ] || stop "md5 of smoke_fault_check.py"
( cd $R2 && awk '{print $2}' MD5_SW5.txt | xargs md5sum > MD5_SW6.txt && md5sum -c --quiet MD5_SW6.txt ) || stop "could not write MD5_SW6.txt"
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $D/sw_dev.jsonl $R2/scripts/sw_fault_stats.py $R2/scripts/smoke_fault_check.py; do
  [ -s $f ] || stop "missing $f"
done
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
[ -f $C/$SFT/DONE ] && [ -d $C/$SFT/dist/iter_$(printf %07d $LAST_SFT) ] || stop "$SFT: no finished checkpoint"
for m in sw_rl3_B_s1 sw_rl5_s1; do [ -d $C/$m/dist/iter_0000059 ] || stop "$m: no checkpoint"; done
for m in sft rl3_B rl5; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
timeout -s KILL 120 /root/arl_env/mamba/envs/slime/bin/python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==2 else 1)" 2>/dev/null || stop "CUDA is not usable on this machine"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_RL=$((RL_STEPS-1))
log "STAGE10 START (ScienceWorld experiment 1: spurious failures, p=$FP; RL from $SFT as sw_rl3_B_s1 plus failures in training; pkg6 installed, MD5_SW6.txt; OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage10.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
fstats(){ log "failures: $(python3 $R2/scripts/sw_fault_stats.py $1 $E/$1/rows.jsonl 2>&1 | tail -1 | cut -c1-330)"; }

# 0) the two existing models on dev with failures
evaluate rl3_B_f10 sw_rl3_B_s1 59 $FP
fstats rl3_B_f10
pair "RL3 B with failures - RL3 B without" rl3_B_f10 rl3_B
evaluate rl5_f10 sw_rl5_s1 59 $FP
fstats rl5_f10
pair "RL5 with failures - RL5 without" rl5_f10 rl5

RLARGS=(INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT TRAIN_DATA=$BAL ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=traj SW_REWARD=v3 SW_FAULT_P=$FP)
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"

# 1) smoke
if [ ! -f $C/$SMOKE/DONE ]; then
  [ -e $C/$SMOKE ] && stop "$SMOKE exists without DONE (an earlier smoke failed)"
fi
run $SMOKE run_swrl.sh 18 NUM_ROLLOUT=2 SAVE_INTERVAL=2 EVAL_INTERVAL=2 "${RLARGS[@]}" "$SCHED"
chk=$(python3 $R2/scripts/smoke_fault_check.py $C/$SMOKE 2>&1 | tail -1)
log "smoke $SMOKE check: $(echo "$chk" | cut -c1-480) | 'do not add up' errors: $(grep -a -c 'do not add up' $R2/logs/$SMOKE.out) | unknown sid: $(grep -a -c 'unknown sid' $R2/logs/$SMOKE.out)"
case "$chk" in OK*) ;; *) stop "the experiment-1 smoke did not pass" ;; esac
for d in $C/$SMOKE/dist/iter_* $C/$SMOKE/hf/*; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $SMOKE/${d#$C/$SMOKE/} (checkpoint of a passed ScienceWorld smoke, H-r2-32)" | tee -a $CLOG
done

# 2) the formal run
run $RL run_swrl.sh 18 NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 "${RLARGS[@]}" "$SCHED"
[ -d $C/$RL/dist/iter_$(printf %07d $LAST_RL) ] || stop "$RL: no final checkpoint"
log "$RL: training failure rate (first / last step): $(grep -a '"kind": "rollout"' $C/$RL/metrics.jsonl | sed -n '1p;$p' | python3 -c "import sys,json; print(' '.join('%.3f' % json.loads(l).get('finrl/sw_fault_rate', -1) for l in sys.stdin))" 2>&1 | cut -c1-40)"

# 3) evaluations and comparisons
evaluate rl6_F $RL $LAST_RL 0 keep
evaluate rl6_F_f10 $RL $LAST_RL $FP
fstats rl6_F_f10
pair "RL6 F - RL3 B, both WITH failures (main)" rl6_F_f10 rl3_B_f10
pair "RL6 F - RL3 B, both without failures (cost)" rl6_F rl3_B
pair "RL6 F with failures - RL6 F without" rl6_F_f10 rl6_F
pair "RL6 F - RL5, both with failures" rl6_F_f10 rl5_f10
tgroups rl3_B,rl6_F,rl3_B_f10,rl6_F_f10 rl6_F_f10:rl3_B_f10 rl6_F:rl3_B
log "sw result (score / completion %, macro): without failures RL3 B $(macro $E/rl3_B/summary.json) / $(msucc $E/rl3_B/summary.json) | RL6 F $(macro $E/rl6_F/summary.json) / $(msucc $E/rl6_F/summary.json) || with failures RL3 B $(macro $E/rl3_B_f10/summary.json) / $(msucc $E/rl3_B_f10/summary.json) | RL5 $(macro $E/rl5_f10/summary.json) / $(msucc $E/rl5_f10/summary.json) | RL6 F $(macro $E/rl6_F_f10/summary.json) / $(msucc $E/rl6_F_f10/summary.json)"
log "STAGE10 DONE"
