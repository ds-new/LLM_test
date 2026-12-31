#!/bin/bash
# stage5a2_chain.sh (re-check after the first SFT smoke failed in its in-training evaluation) -- round 5 (ScienceWorld, EVAL_PLAN deviation 17), first GPU part, queued behind stage 4:
#   1) greedy dev evaluation of the base model (142 dev episodes) -> the numbers the target line will be written from
#   2) three smokes: RL per-episode credit (T), RL per-step credit (S), SFT -- 2 / 2 / 3 steps (the SFT smoke also runs the in-training dev evaluation)
# Only train / dev variations (the launchers refuse test files). A failed smoke is logged and the next one still runs.
# Checkpoints of a PASSED smoke are deleted (human approval 12-06 11:19); nothing else is deleted.   Env: DRY=1.
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; SWRL=$R2/swrl; E=$R2/eval
BASE=$ARL/models/Qwen3-4B-Instruct-2507; CLOG=$R2/logs/cleanup.log; DRY=${DRY:-0}; NFAIL=0
log(){ if [ "$DRY" = 1 ]; then echo "[dry] $*"; else echo "[$(date '+%F %T')] $*" | tee -a $ST; fi; }
stop(){ log "STAGE5A2 STOP: $*"; exit 3; }
note(){ log "STAGE5A2 PART FAILED: $*"; NFAIL=$((NFAIL+1)); }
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
for f in $SWRL/run_swrl.sh $SWRL/run_swsft.sh $SWRL/posteval_sw.sh $R2/data/sw/sw_train.jsonl $R2/data/sw/sw_dev.jsonl $R2/data/sw/sw_sft_tok.jsonl; do
  [ -s $f ] || stop "missing $f"
done
( cd $R2 && md5sum -c --quiet MD5_SW2A.txt MD5_SW2B.txt ) || stop "swrl md5 mismatch"

[ "$DRY" = 1 ] || log "STAGE5A2 START: re-check of the two in-training evaluation paths with a pool of 144 workers (free $(free_gb)G)"

# ---- 1: base model on the dev variations
S=$E/sw_dev/base/summary.json
if [ "$DRY" = 1 ]; then
  DRY=1 MODELS="base=$BASE" bash $SWRL/posteval_sw.sh 2>&1 | tail -2 | cut -c1-300
elif [ -s $S ]; then log "sw dev base: skip (done)"
else
  wait_gpu || stop "GPUs not free before the base evaluation"
  MODELS="base=$BASE" bash $SWRL/posteval_sw.sh > $R2/logs/sw_posteval_base.out 2>&1
  [ -s $S ] || stop "base dev evaluation failed (see logs/sw_posteval_base.out)"
fi
[ "$DRY" = 1 ] || log "sw dev base: $(python3 -c "
import json,sys
s=json.load(open('$S'))
print(' '.join('%s=%s'%(k,round(s[k],4) if isinstance(s[k],float) else s[k]) for k in ('n','macro_score','macro_success','micro_score','n_infra_fail','seconds') if k in s))
pt=s.get('per_task') or s.get('tasks') or {}
if isinstance(pt,dict): print(' | '+' '.join('%s:%s'%(k[:18], round(v.get('score',v.get('mean_score',0)),1) if isinstance(v,dict) else v) for k,v in list(pt.items())[:13]))
" 2>&1 | tr '\n' ' ' | cut -c1-600)"

# ---- 2: smokes
smoke(){ # name launcher [VAR=value ...]
  local name=$1 sh=$2 g rc d; shift 2
  if [ "$DRY" = 1 ]; then log "smoke $name: $sh $*"; env DRY=1 MODE=smoke RUN_NAME=$name "$@" bash $SWRL/$sh 2>&1 | grep -o 'sw_generate[.a-z_]*\|step_slime[.a-z_]*\|--num-rollout [0-9]*\|sw_sft_tok.jsonl' | sort | uniq -c | tr '\n' ' '; echo; return 0; fi
  g=$(free_gb)
  [ "${g:-0}" -ge 12 ] || { note "only ${g} G free before smoke $name"; return 1; }
  wait_gpu || { note "GPUs not free before smoke $name"; return 1; }
  env MODE=smoke RUN_NAME=$name "$@" bash $SWRL/$sh > $R2/logs/$name.out 2>&1
  rc=$?
  log "smoke $name rc=$rc | $(grep -a 'SW_SPEED summary' $R2/logs/$name.out | tail -1 | cut -c1-160) | $(grep -a 'sw pool memory' $R2/logs/$name.out | tail -1 | cut -c1-80)"
  [ -s $C/$name/metrics.jsonl ] && log "smoke $name last metrics: $(grep -a '"kind": "rollout"' $C/$name/metrics.jsonl | tail -1 | cut -c1-700)"
  [ $rc -eq 0 ] || { note "smoke $name rc=$rc (see logs/$name.out); its files are kept"; return 1; }
  log "smoke $name in-training dev evaluation: $(grep -a '"kind": "eval"' $C/$name/metrics.jsonl | tail -1 | grep -o '"eval/sw_dev/\(score\|success\|steps\|n\)": *[0-9.eE+-]*' | tr '\n' ' ' | cut -c1-200)"
  grep -aq '"eval/sw_dev/score"' $C/$name/metrics.jsonl || { note "smoke $name: no in-training evaluation record; its files are kept"; return 1; }
  for d in $C/$name/dist/iter_* $C/$name/hf/*; do
    [ -d "$d" ] && [ ! -L "$d" ] || continue
    rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted $name/${d#$C/$name/} (human approval 12-06 11:19: checkpoints of a passed ScienceWorld smoke)" | tee -a $CLOG
  done
  log "smoke $name passed; free $(free_gb)G"
}
# 142 dev episodes are evaluated at once; with fewer pool workers than episodes the blocked /open calls use up the
# client threads and the running episodes starve (first SFT smoke: "unknown sid" after the 600 s idle reaping).
smoke sw_smoke_sft2_s1 run_swsft.sh EVAL_INTERVAL=3 SW_WORKERS=144
smoke sw_smoke_Te_s1 run_swrl.sh NUM_ROLLOUT=2 ROLLOUT_BATCH=1 N_SAMPLES=8 EVAL_INTERVAL=2 SW_WORKERS=144
[ "$DRY" = 1 ] && { log "STAGE5A2 DONE (dry)"; exit 0; }
log "STAGE5A2 DONE (failed parts: $NFAIL)"
