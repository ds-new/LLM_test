#!/bin/bash
# 2026-12-29 22:35 check: positive maximum output logit split by position and token (22000, 22889), after chain C. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_2240.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_2240_logitsplit.py 22000 22889 > logitsplit_2240.log 2>&1
echo "done $(date +%T)"
