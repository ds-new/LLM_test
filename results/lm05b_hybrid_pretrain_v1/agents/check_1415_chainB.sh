#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 15000 base,zero,zeroctl 8 > ablate3_15000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_1415_ablate4.py 15000 cf,pos 8 > ablate4_15000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 15000 floorall_h0,floorall5 8 > ablate5_15000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_1415_dupnll.py 15000 > dupnll_1415.log 2>&1
nice -n 19 python3 check_1415_did.py > did_1415.log 2>&1
echo "did done $(date +%T)"
nice -n 19 python3 check_0200_swap.py 7671 15000 > swap_1415.log 2>&1
echo "done $(date +%T)"
