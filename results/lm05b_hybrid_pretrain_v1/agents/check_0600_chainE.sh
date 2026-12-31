#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainD_0600.log; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0200_l23.py 3 17 12000 13000 > l03p17_0600.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 18 12000 13000 > l03p18_0600.log 2>&1
echo "l03 pairs done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 7 18 12000 13000 > l07p18_0600.log 2>&1
echo "l07 pair done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 12000 13000 > l23p19_0600.log 2>&1
echo "done $(date +%T)"
