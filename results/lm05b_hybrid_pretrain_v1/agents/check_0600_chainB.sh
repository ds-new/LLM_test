#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 13000 base,zero,zeroctl 8 > ablate3_13000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_0200_ablate4.py 13000 pos,cf 8 > ablate4_13000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 13000 floorall_h0,floorall5 8 > ablate5_13000.log 2>&1
echo "ablate5 done $(date +%T)"
nice -n 19 python3 check_0600_dupnll.py 13000 > dupnll_0600.log 2>&1
nice -n 19 python3 check_0600_did.py > did_0600.log 2>&1
echo "done $(date +%T)"
