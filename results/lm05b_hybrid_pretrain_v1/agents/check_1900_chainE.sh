#!/bin/bash
# 2026-12-29 18:56 check: positive maximum output logit split by position and token (21000, 22000), after chain C. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_1900.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1900_logitsplit.py 21000 22000 > logitsplit_1900.log 2>&1
echo "done $(date +%T)"
