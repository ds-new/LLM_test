#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainA_0200.log; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 15 11000 12000 > l23_0200.log 2>&1
echo "done $(date +%T)"

