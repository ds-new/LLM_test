#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 14000 base,zero,zeroctl 8 > ablate3_14000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_0200_ablate4.py 14000 pos,cf 8 > ablate4_14000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 14000 floorall_h0,floorall5 8 > ablate5_14000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_1010_dupnll.py 14000 > dupnll_1010.log 2>&1
nice -n 19 python3 check_1010_did.py > did_1010.log 2>&1
echo "did done $(date +%T)"
nice -n 19 python3 check_0200_swap.py 7671 14000 > swap_1010.log 2>&1
echo "done $(date +%T)"
