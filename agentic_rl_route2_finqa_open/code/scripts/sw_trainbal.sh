#!/bin/bash
# build data/sw/sw_train_bal.jsonl with a small temporary environment pool (CPU only)
set -u
R2=/root/autodl-tmp/arl/r2; SW_DIR=$R2/swrl; DRY=0; export SW_PORT=8781
export JAVA_TOOL_OPTIONS="-Xmx2g -XX:+UseSerialGC"
source $SW_DIR/sw_pool.sh
sw_pool_start 12 $R2/logs/sw_trainbal_pool.log || exit 3
python3 $R2/scripts/sw_trainbal.py --url "$SW_URL" --train $R2/data/sw/sw_train.jsonl --dev $R2/data/sw/sw_dev.jsonl --out $R2/data/sw/sw_train_bal.jsonl --per-task 120
echo "rc=$?"
sw_pool_stop
md5sum $R2/data/sw/sw_train.jsonl $R2/data/sw/sw_dev.jsonl $R2/data/sw/sw_train_bal.jsonl
