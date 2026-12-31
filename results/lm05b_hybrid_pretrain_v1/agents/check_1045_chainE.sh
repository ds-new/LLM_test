#!/bin/bash
# 2026-12-29 10:45 check: positive maximum output logit split by position and token (19000, 20000), after chain C. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_1045.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1045_logitsplit.py 19000 20000 > logitsplit_1045.log 2>&1
echo "done $(date +%T)"
