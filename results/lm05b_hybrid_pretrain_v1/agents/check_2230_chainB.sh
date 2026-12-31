#!/bin/bash
# 2026-12-28 22:30 check, step 17000: layer-0 ablations, swap and the 64-document duplicate DiD (items 6-7). nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 17000 base,zero,zeroctl 8 > ablate3_17000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_1415_ablate4.py 17000 cf,pos 8 > ablate4_17000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 17000 floorall_h0,floorall5 8 > ablate5_17000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_2230_dupnll.py 17000 > dupnll_2230.log 2>&1
nice -n 19 python3 check_2230_did.py > did_2230.log 2>&1
echo "did done $(date +%T)"
nice -n 19 python3 check_0200_swap.py 7671 17000 > swap_2230.log 2>&1
echo "done $(date +%T)"
