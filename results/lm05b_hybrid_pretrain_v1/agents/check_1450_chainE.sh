#!/bin/bash
# 2026-12-29 14:50 check: positive maximum output logit split by position and token (20000, 21000), after chain C. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_1450.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1450_logitsplit.py 20000 21000 > logitsplit_1450.log 2>&1
echo "done $(date +%T)"
