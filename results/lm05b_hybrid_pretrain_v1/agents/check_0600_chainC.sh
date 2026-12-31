#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainA_0600.log; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0600_qkall.py 11000 12000 13000 > qkall_0600.log 2>&1
echo "qkall done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 7 19 12000 13000 > l07_0600.log 2>&1
echo "l07 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 19 17 12000 13000 > l19_0600.log 2>&1
echo "done $(date +%T)"
