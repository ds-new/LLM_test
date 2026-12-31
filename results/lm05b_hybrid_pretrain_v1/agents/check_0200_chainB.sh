#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_2155_ablate3.py 12000 base,zero,zeroctl 8 > ablate3_12000.log 2>&1
echo "ablate3 done $(date +%T)"
nice -n 19 python3 check_0200_ablate4.py 12000 pos,cf 8 > ablate4_12000.log 2>&1
echo "ablate4 done $(date +%T)"
nice -n 19 python3 check_0200_dupnll.py 12000 > dupnll_0200.log 2>&1
nice -n 19 python3 check_0200_did.py > did_0200.log 2>&1
echo "done $(date +%T)"

