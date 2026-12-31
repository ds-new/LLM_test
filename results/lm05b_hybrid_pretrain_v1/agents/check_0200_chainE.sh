#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_0200_swap.py 7671 12000 > swap_0200.log 2>&1
echo "swap done $(date +%T)"
nice -n 19 python3 check_0200_ablate5.py 12000 floorall_h0,floorall5,zero_h0 8 > ablate5_12000.log 2>&1
echo "done $(date +%T)"
