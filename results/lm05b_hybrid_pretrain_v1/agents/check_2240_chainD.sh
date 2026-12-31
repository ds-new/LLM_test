#!/bin/bash
# 2026-12-29 22:35 check: 201-document DiD at 22889, then the 32 clean documents, the re-read split with 22889 added and the registered re-read tests (check_2240_reread2.py 22889 22000; registered at 08:45 and, for the 22889 pair (889 steps), at 21:10; the 201-document DiD at 22889 is the time point registered at 03:10, item (6)). nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainB_2240.log 2>/dev/null; do sleep 10; done
while pgrep -f 'check_1010_did201.py' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 22889 > did201_2240.log 2>&1
echo "did201 done $(date +%T)"
nice -n 19 python3 check_0235_clean32.py > clean32_2240.log 2>&1
echo "clean32 done $(date +%T)"
nice -n 19 python3 check_2240_reread.py > reread_2240.log 2>&1
echo "reread done $(date +%T)"
nice -n 19 python3 check_2240_reread2.py 22889 22000 > reread2_2240.log 2>&1
nice -n 19 python3 check_2240_adesc.py > adesc_2240.log 2>&1
echo "done $(date +%T)"
