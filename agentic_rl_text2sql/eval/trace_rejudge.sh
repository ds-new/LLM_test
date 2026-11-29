#!/bin/bash
# trace_rejudge.sh GROUP [MAX_ROLLOUT] -- D13 diagnostic, CPU cores 26-31, read-only on training artefacts.
set -u
A=/root/autodl-tmp/arl; G=$1
source /root/arl_env/activate.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$A/evalkit:$A/sqlrl:/root/arl_env/src/slime"
T=$(date +%m%d%H%M)
exec taskset -c 26-31 nice -n 10 python $A/evalkit/trace_rejudge.py --run-dir $A/ckpt/sqlrl_${G}_s1234 \
  --data $A/data/spider_clean/train_nonempty.jsonl --out $A/state/eval/trace_rejudge/${G}_$T.json $([ -n "${2:-}" ] && echo --max-rollout $2) --complete-only ${COMPLETE_ONLY:-1}
