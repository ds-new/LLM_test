#!/bin/bash
# stage5d_chain.sh -- round 5 (ScienceWorld), RL restarted with the NEW reward (EVAL_PLAN deviation 17 supplement 8,
# human decision 12-07 10:27): SW_REWARD=v2 = progress + 1.0 bonus for completing the task; a failed final action no
# longer takes the progress away. Everything else as in stage5b/5c:
#   0) 2-step smoke (per-step credit, new reward, in-training evaluation); its checkpoint is deleted when it passes
#   1) sw_rl2_T_s1 / sw_rl2_S_s1: RL from the SFT model (sw_sft_s1 step 36), per-episode / per-step credit, 60 steps
#   every model: the FINAL checkpoint, greedy dev evaluation (142 episodes); paired comparisons on BOTH primary
#   metrics (macro score, macro completion) with scripts/sw_pair2.py
# The stopped old-reward run sw_rl_S_s1 is renamed (kept). Deletes: the smoke's checkpoint (when passed) and the
# HF-format duplicate of each of its own checkpoints after its evaluation.   A failure stops the chain.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval/sw_dev
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; PAIR=$R2/scripts/sw_pair2.py; DRY=${DRY:-0}
SFT=sw_sft_s1; SFT_STEPS=36; RL_STEPS=60; SMOKE=sw_smoke_v2S_s1
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE5D STOP: $*"; exit 3; }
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
msucc(){ python3 -c "import json;print('%.1f'%(100*json.load(open('$1'))['macro_success']))"; }
pair(){ log "paired sw dev $1: $(python3 $PAIR $E/$2/rows.jsonl $E/$3/rows.jsonl 2>&1 | head -1 | cut -c1-420)"; }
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
for f in $SWRL/run_swrl.sh $SWRL/posteval_sw.sh $PAIR $R2/data/sw/sw_train.jsonl $R2/data/sw/sw_dev.jsonl; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW3.txt ) || stop "swrl md5 mismatch (MD5_SW3.txt)"
grep -q 'SW_REWARD' $SWRL/sw_env.py || stop "sw_env.py has no SW_REWARD switch"

export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
LAST_SFT=$((SFT_STEPS-1)); LAST_RL=$((RL_STEPS-1))
if [ "$DRY" != 1 ]; then
  grep -q '\] STAGE5C STOPPED on human request' $ST || stop "no 'STAGE5C STOPPED' line: this chain is not applicable"
  [ -f $C/$SFT/DONE ] && [ -d $C/$SFT/dist/iter_$(printf %07d $LAST_SFT) ] || stop "$SFT: no finished SFT checkpoint"
  for m in base sft rl_T; do [ -s $E/$m/summary.json ] || stop "no dev result of $m"; done
  log "STAGE5D START (ScienceWorld RL with the new reward SW_REWARD=v2; JAVA_TOOL_OPTIONS=$JAVA_TOOL_OPTIONS; free $(free_gb)G)"
  if [ -d $C/sw_rl_S_s1 ] && [ ! -f $C/sw_rl_S_s1/DONE ]; then
    [ -e $C/sw_rl_S_s1.oldreward_partial ] && stop "sw_rl_S_s1.oldreward_partial already exists"
    mv $C/sw_rl_S_s1 $C/sw_rl_S_s1.oldreward_partial && mv $R2/logs/sw_rl_S_s1.out $R2/logs/sw_rl_S_s1.oldreward_partial.out || stop "could not rename the stopped run"
    log "renamed the stopped old-reward run: ckpt/sw_rl_S_s1 -> ckpt/sw_rl_S_s1.oldreward_partial (kept)"
  fi
  ( while :; do
      echo "$(date '+%F %T') cur_gb=$(awk '{printf "%.1f", $1/2^30}' /sys/fs/cgroup/memory.current) $(awk '$1=="anon"||$1=="shmem"||$1=="file"{printf "%s_gb=%.1f ", $1, $2/2^30}' /sys/fs/cgroup/memory.stat)$(grep -E '^(max|oom|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')java_gb=$(ps -C java -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}') java_n=$(pgrep -c java)"
      sleep 30
    done ) >> $R2/logs/mem_stage5d.log 2>&1 &
  MEMLOG_PID=$!
  trap 'kill $MEMLOG_PID 2>/dev/null' EXIT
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
  log "memory during $name: $(awk -v t0="$t0s" '$1" "$2>=t0{c=substr($3,8)+0; j=$NF; if(c>mc)mc=c; for(i=1;i<=NF;i++) if($i ~ /^java_gb=/){v=substr($i,9)+0; if(v>mj)mj=v} if($0 ~ /anon_gb=/){split($0,q,"anon_gb="); v=q[2]+0; if(v>ma)ma=v}} END {printf "peak cgroup %.0f GB, peak anon %.0f GB, peak java %.0f GB", mc, ma, mj}' $R2/logs/mem_stage5d.log 2>/dev/null) | $(grep -E '^(max|oom_kill) ' /sys/fs/cgroup/memory.events | tr '\n' ' ')"
  [ $rc -eq 0 ] || stop "failure in $name (see logs/$name.out)"
  touch $C/$name/DONE
}

RLARGS=(SW_REWARD=v2 INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT NUM_ROLLOUT=$RL_STEPS SAVE_INTERVAL=$RL_STEPS EVAL_INTERVAL=10 ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144)
SCHED="EXTRA_ARGS=--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05"

# 0) smoke: 2 steps, per-step credit, new reward, evaluation before training and after step 2
if [ "$DRY" != 1 ] && [ ! -f $C/$SMOKE/DONE ]; then
  [ -e $C/$SMOKE ] && stop "$SMOKE exists without DONE (an earlier smoke failed)"
fi
run $SMOKE run_swrl.sh 18 SW_REWARD=v2 INIT_FROM=$C/$SFT INIT_STEP=$LAST_SFT NUM_ROLLOUT=2 SAVE_INTERVAL=2 EVAL_INTERVAL=2 ROLLOUT_BATCH=16 N_SAMPLES=8 LR=5e-6 SW_WORKERS=144 CREDIT=step "$SCHED"
if [ "$DRY" != 1 ]; then
  chk=$(python3 - $C/$SMOKE <<'PY' 2>&1 | tail -1
import glob, json, sys
d = sys.argv[1]
ro = [json.loads(l) for l in open(d + "/metrics.jsonl") if '"kind": "rollout"' in l]
ev = [json.loads(l) for l in open(d + "/metrics.jsonl") if '"kind": "eval"' in l]
bad = []
if len(ro) != 2: bad.append("rollouts=%d" % len(ro))
if len(ev) < 2: bad.append("evals=%d" % len(ev))
for r in ro:
    ret, sc, su = r.get("finrl/sw_return"), r["finrl/sw_score"], r["finrl/sw_success"]
    if ret is None or ret < sc / 100 + su - 1e-6 or ret > 1 + su + 1e-6: bad.append("return %s vs score %s success %s" % (ret, sc, su))
n = nv2 = nsum = nneg = nsucc = 0
for f in glob.glob(d + "/trace/*.jsonl"):
    for l in open(f):
        e = json.loads(l); s = e["summary"]; n += 1
        nv2 += s.get("reward_mode") == "v2"
        nsum += abs(sum(t["reward"] for t in e["turns"]) - s["return"]) < 1e-6
        nneg += s["score"] < 0; nsucc += bool(s["success"])
        if s["success"] and abs(s["return"] - 2.0) > 1e-6: bad.append("success return %s" % s["return"])
        if s["score"] < 0 and not (0 <= s["return"] <= 1): bad.append("failed-episode return %s" % s["return"])
if n == 0 or nv2 != n or nsum != n: bad.append("trace n=%d v2=%d sums_ok=%d" % (n, nv2, nsum))
print(("FAIL " + "; ".join(bad[:4])) if bad else "OK episodes=%d all reward_mode=v2, step rewards add up; success=%d failed(negative)=%d; mean return %.3f / %.3f" % (n, nsucc, nneg, ro[0]["finrl/sw_return"], ro[1]["finrl/sw_return"]))
PY
)
  e=$(grep -a -c 'do not add up' $R2/logs/$SMOKE.out)
  log "smoke $SMOKE check: $chk | 'do not add up' errors: $e | unknown sid: $(grep -a -c 'unknown sid' $R2/logs/$SMOKE.out)"
  case "$chk" in OK*) ;; *) stop "the new-reward smoke did not pass" ;; esac
  [ "$e" = 0 ] || stop "step rewards do not add up in the smoke"
  for d in $C/$SMOKE/dist/iter_* $C/$SMOKE/hf/*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $SMOKE/${d#$C/$SMOKE/} (checkpoint of a passed ScienceWorld smoke, H-r2-32)" | tee -a $CLOG
  done
fi

# 1) the two arms
for arm in T:traj S:step; do
  a=${arm%%:*}; cr=${arm#*:}; name=sw_rl2_${a}_s1
  run $name run_swrl.sh 18 "${RLARGS[@]}" CREDIT=$cr "$SCHED"
  [ "$DRY" = 1 ] && continue
  [ -d $C/$name/dist/iter_$(printf %07d $LAST_RL) ] || stop "$name: no final checkpoint"
  evaluate rl2_$a $name $LAST_RL
  pair "RL2 $a - SFT" rl2_$a sft
done
[ "$DRY" = 1 ] && { log "STAGE5D DONE (dry)"; exit 0; }
pair "RL2 S - RL2 T (main)" rl2_S rl2_T
pair "RL2 T - RL T (new reward - old reward, per-episode credit)" rl2_T rl_T
pair "RL T (old reward) - SFT" rl_T sft
log "sw result (score / completion %, macro): base $(macro $E/base/summary.json) / $(msucc $E/base/summary.json) | SFT $(macro $E/sft/summary.json) / $(msucc $E/sft/summary.json) | RL T old reward $(macro $E/rl_T/summary.json) / $(msucc $E/rl_T/summary.json) | RL2 T $(macro $E/rl2_T/summary.json) / $(msucc $E/rl2_T/summary.json) | RL2 S $(macro $E/rl2_S/summary.json) / $(msucc $E/rl2_S/summary.json)"
log "STAGE5D DONE"
