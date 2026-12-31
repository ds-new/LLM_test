#!/bin/bash
# 2026-12-29 10:45 check: 201-document DiD at 20000, then the 32 clean documents, the re-read split with 20000 added and the registered re-read tests (check_1045_reread2.py 20000 19000; 08:45 decision). nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainB_1045.log 2>/dev/null; do sleep 10; done
while pgrep -f 'check_1010_did201.py' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 20000 > did201_1045.log 2>&1
echo "did201 done $(date +%T)"
nice -n 19 python3 check_0235_clean32.py > clean32_1045.log 2>&1
echo "clean32 done $(date +%T)"
nice -n 19 python3 check_1045_reread.py > reread_1045.log 2>&1
echo "reread done $(date +%T)"
nice -n 19 python3 check_1045_reread2.py 20000 19000 > reread2_1045.log 2>&1
echo "done $(date +%T)"
