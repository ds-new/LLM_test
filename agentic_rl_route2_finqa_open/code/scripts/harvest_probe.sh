#!/bin/bash
# harvest_probe.sh TRACE OUT [extra fin_harvest args] -- CPU only, low priority; prints the stats json
source /root/arl_env/activate.sh
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
D=/root/autodl-tmp/arl/r2/data/finqa_open
TRACE=$1; OUT=$2; shift 2
date '+START %T'
nice -n 19 python3 /root/autodl-tmp/arl/r2/finrl_v11/fin_harvest.py --trace $TRACE --data $D/train_k3.jsonl --pages $D/pages.jsonl --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507 --out $OUT "$@"
echo PROBE_RC=$?
date '+END %T'
