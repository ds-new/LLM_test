#!/bin/bash
# 2026-12-28 02:35 check: 201-document DiD at 18000, then the re-read split with 18000 added. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainB_0235.log 2>/dev/null; do sleep 10; done
while pgrep -f 'check_1010_did201.py' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 18000 > did201_0235.log 2>&1
echo "did201 done $(date +%T)"
nice -n 19 python3 check_0235_clean32.py > clean32_0235.log 2>&1
echo "clean32 done $(date +%T)"
nice -n 19 python3 check_0235_reread.py > reread_0235.log 2>&1
echo "done $(date +%T)"
