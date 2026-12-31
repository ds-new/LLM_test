#!/bin/bash
# every distinct variation of sw_train_bal.jsonl once under the 160 MB heap limit (open without gold + gold replay)
set -u
R2=/root/autodl-tmp/arl/r2; SW_DIR=$R2/swrl; DRY=0; export SW_PORT=8782
export JAVA_TOOL_OPTIONS="-Xmx160m -XX:+UseSerialGC"
python3 -c "
import json
seen=set(); out=open('/tmp/bal_distinct.jsonl','w'); n=0
for l in open('$R2/data/sw/sw_train_bal.jsonl'):
    d=json.loads(l)
    if d['label'] in seen: continue
    seen.add(d['label']); out.write(l); n+=1
print('distinct rows', n)"
source $SW_DIR/sw_pool.sh
sw_pool_start 24 $R2/logs/sw_memtest_bal_pool.log || exit 3
n=$(wc -l < /tmp/bal_distinct.jsonl)
python3 $R2/scripts/sw_memtest.py "$SW_URL" /tmp/bal_distinct.jsonl $(( (n + 141) / 142 )) "$SW_POOL_PID"
echo "rc=$? pool memory $(sw_pool_mem)"
sw_pool_stop
echo MEMTEST_BAL_DONE
