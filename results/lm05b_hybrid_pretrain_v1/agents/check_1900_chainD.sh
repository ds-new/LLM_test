#!/bin/bash
# 2026-12-29 18:56 check: 201-document DiD at 22000, then the 32 clean documents, the re-read split with 22000 added and the registered re-read tests (check_1900_reread2.py 22000 21000; registered at 08:45 and, for the 22000 pair, at 17:05). nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainB_1900.log 2>/dev/null; do sleep 10; done
while pgrep -f 'check_1010_did201.py' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 22000 > did201_1900.log 2>&1
echo "did201 done $(date +%T)"
nice -n 19 python3 check_0235_clean32.py > clean32_1900.log 2>&1
echo "clean32 done $(date +%T)"
nice -n 19 python3 check_1900_reread.py > reread_1900.log 2>&1
echo "reread done $(date +%T)"
nice -n 19 python3 check_1900_reread2.py 22000 21000 > reread2_1900.log 2>&1
echo "done $(date +%T)"
