#!/bin/bash
# 2026-12-29 06:40 check, step 19000: layer-0 ablations, swap and the 64-document duplicate DiD (items 6-7). nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 19000 base,zero,zeroctl 8 > ablate3_19000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_1415_ablate4.py 19000 cf,pos 8 > ablate4_19000.log 2>&1
echo "ablate4 done $(date +%T)"
python3 check_0235_cfpos.py 18000 19000 > cfpos_0640.log 2>&1
echo "cfpos done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 19000 floorall_h0,floorall5 8 > ablate5_19000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_0640_dupnll.py 19000 > dupnll_0640.log 2>&1
nice -n 19 python3 check_0640_did.py > did_0640.log 2>&1
echo "did done $(date +%T)"
nice -n 19 python3 check_0200_swap.py 7671 19000 > swap_0640.log 2>&1
echo "done $(date +%T)"
