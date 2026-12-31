#!/bin/bash
# 2026-12-29 14:50 check: L03 decomposition continued at 21000 (L03 17/49 is still in (4a) by the 11:15 contribution line, 12:50 decision): the contributions of the bound pair 16/48 and of non-rotary channel 117 to L03 global max, 20000 vs 21000 (pair 17/49 is in chain A). Starts after chain E, so that at most two heavy jobs run. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainE_1450.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_l23.py 3 16 20000 21000 > l03p16_1450.log 2>&1
echo "l03p16 done $(date +%T)"
nice -n 19 python3 check_2155_l03.py 3 117 20000 21000 > l03c117_1450.log 2>&1
echo "done $(date +%T)"
