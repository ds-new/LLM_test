#!/bin/bash
# 2026-12-28 22:30 check: positive maximum output logit split by position and token (16000, 17000), after chain C. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_2230.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_2230_logitsplit.py 16000 17000 > logitsplit_2230.log 2>&1
echo "done $(date +%T)"
