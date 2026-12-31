#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainB_1010.log; do sleep 10; done
while pgrep -f 'check_1010_did201.py --select' > /dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_did201.py 10000 14000 > did201_1010.log 2>&1
echo "done $(date +%T)"
