#!/bin/bash
# stage6_pre.sh -- first step on the new machine (EVAL_PLAN deviation 17 addendum 10, written 12-07 21:22):
# re-evaluate the SFT model on the 142 dev episodes as "sft_m2" (the old-machine result eval/sw_dev/sft is kept),
# pair the two, then run the round-6 chain (stage6_chain.sh v2). Round 6 runs in either case; the pairing only
# decides which SFT / RL2 numbers the round-6 arms are compared with.
# Deletes only: the temporary HF conversion made by bench/serve_run.sh (its own cleanup) and any HF-format
# duplicate left under ckpt/sw_sft_s1/hf (approved class: HF duplicates of ScienceWorld checkpoints after evaluation).
set -u
ARL=/root/autodl-tmp/arl; R2=$ARL/r2; C=$R2/ckpt; ST=$R2/state/main_status.txt; E=$R2/eval/sw_dev; CLOG=$R2/logs/cleanup.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $ST; }
free_gb(){ df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc 0-9; }
export JAVA_TOOL_OPTIONS="${SW_JAVA_OPTS:?SW_JAVA_OPTS = JVM options for the environment pool}"
grep -q 'stage 5d halted on human request' $ST || { log "STAGE6 STOP: no 'stage 5d halted' line"; exit 3; }
( cd $R2 && md5sum -c --quiet MD5_SW4.txt ) || { log "STAGE6 STOP: swrl md5 mismatch (MD5_SW4.txt)"; exit 3; }
SRC=$C/sw_sft_s1/dist/iter_0000035
[ -d $SRC ] || { log "STAGE6 STOP: no SFT checkpoint at $SRC"; exit 3; }
log "STAGE6 PRE (new machine: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | sed 's/^ *//' | tr '\n' ' '), driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), memory limit $(awk '{printf "%.0f", $1/2^30}' /sys/fs/cgroup/memory.max) GiB, free $(free_gb)G): greedy dev re-evaluation of the SFT model as sft_m2"
if [ ! -s $E/sft_m2/summary.json ]; then
  MIN_FREE_GB=10 MODELS="sft_m2=$SRC" bash $R2/swrl/posteval_sw.sh > $R2/logs/sw_posteval_sft_m2.out 2>&1
fi
[ -s $E/sft_m2/summary.json ] || { log "STAGE6 STOP: the SFT re-evaluation on the new machine failed (logs/sw_posteval_sft_m2.out)"; exit 3; }
log "sw dev sft_m2: $(python3 -c "
import json
s=json.load(open('$E/sft_m2/summary.json'))
print(' '.join('%s=%s'%(k,round(s[k],4) if isinstance(s[k],float) else s[k]) for k in ('n','macro_score','macro_success','micro_score','n_infra_fail') if k in s))" 2>&1 | cut -c1-200)"
log "paired sw dev SFT new machine - SFT old machine: $(python3 $R2/scripts/sw_pair2.py $E/sft_m2/rows.jsonl $E/sft/rows.jsonl 2>&1 | head -1 | cut -c1-420)"
log "sft_m2 vs sft, episode by episode: $(python3 -c "
import json
def ld(p):
    d={}
    for r in map(json.loads,open(p)):
        if 'summary' not in r: continue
        s=r['summary']
        d[r['label']]=float(s['score'])
    return d
a=ld('$E/sft_m2/rows.jsonl'); b=ld('$E/sft/rows.jsonl'); k=sorted(set(a)&set(b))
print('common %d, identical score %d, mean abs score diff %.2f' % (len(k), sum(a[x]==b[x] for x in k), sum(abs(a[x]-b[x]) for x in k)/max(1,len(k))))" 2>&1 | tail -1 | cut -c1-200)"
for d in $C/sw_sft_s1/hf/*; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  rm -rf -- "$d" && echo "[$(date '+%F %T')] deleted sw_sft_s1/hf/$(basename $d) (HF-format duplicate of a kept ScienceWorld checkpoint, after its evaluation)" | tee -a $CLOG
done
exec bash $R2/scripts/stage6_chain.sh
