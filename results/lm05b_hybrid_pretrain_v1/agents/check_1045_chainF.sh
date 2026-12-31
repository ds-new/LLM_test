#!/bin/bash
# 2026-12-29 10:45 check: L03 decomposition continued at 20000, as registered at 06:40 after the 19000 (4a) extra measurement: the contributions of the bound pair 16/48 and of non-rotary channel 117 to L03 global max, 19000 vs 20000 (pair 17/49 is in chain A). Starts after chain E, so that at most two heavy jobs run. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainE_1045.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_l23.py 3 16 19000 20000 > l03p16_1045.log 2>&1
echo "l03p16 done $(date +%T)"
nice -n 19 python3 check_2155_l03.py 3 117 19000 20000 > l03c117_1045.log 2>&1
echo "done $(date +%T)"
