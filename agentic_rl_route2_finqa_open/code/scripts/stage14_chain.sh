#!/bin/bash
# stage14_chain.sh -- human decision 12-09 09:00, third item (EVAL_PLAN deviation 17 addendum 20): experiment 2 again
#   with the prefix trained too (sw_generate.py / sw_rewards.py pkg8: SW_BRANCH=2, SW_CREDIT=branch, per-token
#   advantages through step_slime.token_advantages).  Waits for a new "STAGE13 DONE" after line AFTER_LINE (a
#   "STAGE13 STOP" ends this job without starting anything), installs the pkg8 files from _up/up35 (nothing else is
#   running then),
#   1) sw_smoke_branch2_s1: 2 steps, checked, its checkpoint deleted when it passes
#   2) sw_rl10_BR2_s1: RL from sw_sft_s1 as sw_rl3_B_s1, plus SW_BRANCH=2 and the two-level credit
#   3) dev evaluation (rl10_BR2), paired comparisons (main: RL10 BR2 - RL3 B), readings from the credit records.
#   Deletes only: the passed smoke's checkpoint and the HF-format duplicate of its own checkpoint after the evaluation.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev; D=$R2/data/sw
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; TC=$R2/scripts/sw_task_counts.py; DRY=0
SFT=sw_sft_s1; LAST_SFT=35; RL=sw_rl10_BR2_s1; RL_STEPS=60; SMOKE=sw_smoke_branch2_s1; UP=$R2/_up/up35; BAL=$D/sw_train_bal.jsonl; DEMOS=$D/sw_demos.jsonl
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE14 STOP: $*"; exit 3; }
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage14.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}
AFTER_LINE=${AFTER_LINE:?AFTER_LINE = number of lines of the status file when this job was queued}
while :; do
  new=$(tail -n +$((AFTER_LINE+1)) $ST)
  echo "$new" | grep -q '\] STAGE13 DONE' && break
  if echo "$new" | grep -q '\] STAGE13 STOP'; then log "STAGE14 not started: STAGE13 stopped (waiting for the human)"; exit 4; fi
  sleep 30
done
unset SW_DEMO_FILE SW_DEMO_SLOT SW_FAULT_P SW_FAULT_P_EVAL SW_BRANCH
for i in $(seq 1 36); do pgrep -f 'train.py|sglang|sw_server' >/dev/null || break; sleep 5; done
pgrep -f 'train.py|sglang|sw_server' >/dev/null && stop "other training / serving processes are still running"
# install pkg8 (SW_BRANCH=2 / SW_CREDIT=branch; identical behaviour when the switches are off)
G7=4008567415696a7ebf04d981cf093095; W7=1842c3e3127167d8f566022c87ae4088; G8=a75e061bfe6e66ea6ac19a4d34ab1cfb; W8=f986805259ad9e424a8049733f12ca2f
md5of(){ md5sum < $1 | cut -c1-32; }
{ [ "$(md5of $SWRL/sw_generate.py)" = $G7 ] && [ "$(md5of $SWRL/sw_rewards.py)" = $W7 ]; } || { [ "$(md5of $SWRL/sw_generate.py)" = $G8 ] && [ "$(md5of $SWRL/sw_rewards.py)" = $W8 ]; } || stop "swrl/ is neither pkg7 nor pkg8"
for f in sw_generate.py sw_rewards.py; do
  [ -s $UP/$f ] || stop "missing $UP/$f"
  [ -e $UP/$f.pkg7.bak ] || cp $SWRL/$f $UP/$f.pkg7.bak
  cp $UP/$f $SWRL/$f
done
cp $UP/smoke_branch2_check.py $UP/sw_branch2_stats.py $R2/scripts/
[ "$(md5of $SWRL/sw_generate.py)" = $G8 ] || stop "md5 of sw_generate.py"
[ "$(md5of $SWRL/sw_rewards.py)" = $W8 ] || stop "md5 of sw_rewards.py"
[ "$(md5of $R2/scripts/smoke_branch2_check.py)" = acc948b26ad404e0b8c0fc2b0c3ef4e2 ] || stop "md5 of smoke_branch2_check.py"
[ "$(md5of $R2/scripts/sw_branch2_stats.py)" = 41f567b59a93207ad3fc4b6519da3caf ] || stop "md5 of sw_branch2_stats.py"
( cd $R2 && awk '{print $2}' MD5_SW7.txt | xargs md5sum > MD5_SW8.txt && md5sum -c --quiet MD5_SW8.txt ) || stop "could not write MD5_SW8.txt"
[ -s $R2/algo/sqlrl2/step_slime.py ] || stop "missing algo/sqlrl2/step_slime.py (per-token advantage hook)"
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $TC $BAL $D/sw_dev.jsonl $R2/scripts/sw_fault_stats.py; do
  [ -s $f ] || stop "missing $f"
done
[ "$(wc -l < $BAL)" = 1560 ] || stop "unexpected number of rows in $BAL"
[ -f $C/$SFT/DONE ] && [ -d $C/$SFT/dist/iter_$(printf %07d $LAST_SFT) ] || stop "$SFT: no finished checkpoint"
for m in sft rl3_B rl5 rl7_BR rl8_B100 rl9_F5; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
[ "${OMP_NUM_THREADS:-0}" -ge 1 ] 2>/dev/null || stop "OMP_NUM_THREADS is not a positive integer (${OMP_NUM_THREADS:-unset})"
timeout -s KILL 120 /root/arl_env/mamba/envs/slime/bin/python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==2 else 1)" 2>/dev/null || stop "CUDA is not usable on this machine"
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_RL=$((RL_STEPS-1))
( while :; do
    echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
    sleep 30
  done ) >> $R2/logs/mem_stage14.log 2>&1 &
MEMLOG_PID=$!
trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05 --custom-advantage-function-path step_slime.token_advantages"
res(){ echo "$1 $(macro $E/$2/summary.json) / $(msucc $E/$2/summary.json)"; }
log "STAGE14 START (ScienceWorld experiment 2, improved: shared prefix, prefix trained with two-level credit; RL from $SFT as sw_rl3_B_s1 plus SW_BRANCH=2 SW_CREDIT=branch; pkg8 installed, MD5_SW8.txt; OMP_NUM_THREADS=$OMP_NUM_THREADS; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
brm(){ grep -a '"kind": "rollout"' $C/$1/metrics.jsonl | sed -n '1p;$p' | python3 -c "import sys,json; print(' / '.join('from the start %.2f, sharing a prefix %.2f, mean step %.1f, trunk ended %.2f, diverged %.3f, timeout %.3f' % tuple(json.loads(l).get('finrl/sw_branch_' + k, -1) for k in ('scratch', 'rate', 't', 'trunk_ended', 'diverged', 'timeout')) for l in sys.stdin))" 2>&1 | cut -c1-300; }
RLARGS=(INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT TRAIN_DATA=$BAL ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=branch SW_REWARD=v3 SW_BRANCH=2)

# 1) smoke
if [ ! -f $C/$SMOKE/DONE ]; then
  [ -e $C/$SMOKE ] && stop "$SMOKE exists without DONE (an earlier smoke failed)"
fi
run $SMOKE run_swrl.sh 18 NUM_ROLLOUT=2 SAVE_INTERVAL=2 EVAL_INTERVAL=2 "${RLARGS[@]}" "$SCHED"
grep -q -- '--custom-advantage-function-path step_slime.token_advantages' $C/$SMOKE/command.txt || stop "the smoke ran without the per-token advantage hook"
chk=$(python3 $R2/scripts/smoke_branch2_check.py $C/$SMOKE 8 $R2/logs/$SMOKE.out 2>&1 | tail -1)
log "smoke $SMOKE check: $(echo "$chk" | cut -c1-760) | unknown sid: $(grep -a -c 'unknown sid' $R2/logs/$SMOKE.out) | different loop: $(grep -a -c 'attached to a different loop' $R2/logs/$SMOKE.out)"
case "$chk" in OK*) ;; *) stop "the improved experiment-2 smoke did not pass" ;; esac
for d in $C/$SMOKE/dist/iter_* $C/$SMOKE/hf/*; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $SMOKE/${d#$C/$SMOKE/} (checkpoint of a passed ScienceWorld smoke, H-r2-32)" | tee -a $CLOG
done

# 2) the formal run
run $RL run_swrl.sh 18 NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 "${RLARGS[@]}" "$SCHED"
[ -d $C/$RL/dist/iter_$(printf %07d $LAST_RL) ] || stop "$RL: no final checkpoint"
log "$RL: branching in training (first / last step): $(brm $RL)"

# 3) evaluation, comparisons, readings
evaluate rl10_BR2 $RL $LAST_RL
pair "RL10 BR2 - RL3 B (main: prefix-trained branching against independent rollouts)" rl10_BR2 rl3_B
pair "RL10 BR2 - RL7 BR (prefix trained against prefix not trained)" rl10_BR2 rl7_BR
pair "RL10 BR2 - RL5" rl10_BR2 rl5
pair "RL10 BR2 - RL8 B100" rl10_BR2 rl8_B100
tgroups rl3_B,rl7_BR,rl8_B100,rl9_F5,rl10_BR2 rl10_BR2:rl3_B rl10_BR2:rl7_BR
python3 $R2/scripts/sw_branch2_stats.py $C/$RL $BAL 2>&1 | while read -r l; do log "branching: $(echo "$l" | cut -c1-420)"; done
log "sw result (score / completion %, macro): $(res 'RL3 B' rl3_B) | $(res RL5 rl5) | $(res 'RL7 BR' rl7_BR) | $(res 'RL8 B100' rl8_B100) | $(res 'RL9 F5' rl9_F5) | $(res 'RL10 BR2' rl10_BR2)"
log "STAGE14 DONE"
