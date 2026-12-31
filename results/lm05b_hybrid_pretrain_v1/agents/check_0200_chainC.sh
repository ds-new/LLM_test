#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^ablate3 done' chainB_0200.log; do sleep 15; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_ablate4.py 12000 posall 8 > ablate4b_12000.log 2>&1
echo "done $(date +%T)"

