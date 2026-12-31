#!/bin/bash
# After chain B: score the 201-document DiD at 15000 (10000 and 14000 are cached in did201.json).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainB_1415.log 2>/dev/null; do sleep 10; done
while pgrep -f 'check_1010_did201.py' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 15000 > did201_1415.log 2>&1
echo "done $(date +%T)"
