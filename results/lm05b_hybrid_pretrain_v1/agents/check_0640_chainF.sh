#!/bin/bash
# 2026-12-29 06:40 check: the (4a) extra measurement for L03 (20-sequence p99.9 +3.16% per 1000 steps, line 3%; logit6_0640.log):
# the contributions of the layer's bound pair 16/48 and of non-rotary channel 117 to L03's global max, 18000 vs 19000 (pair
# 17/49 is already in chain A). Starts after chain E, so that at most two heavy jobs run. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainE_0640.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_l23.py 3 16 18000 19000 > l03p16_0640.log 2>&1
echo "l03p16 done $(date +%T)"
nice -n 19 python3 check_2155_l03.py 3 117 18000 19000 > l03c117_0640.log 2>&1
echo "done $(date +%T)"
