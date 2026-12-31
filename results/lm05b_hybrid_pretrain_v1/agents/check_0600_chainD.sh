#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainC_0600.log; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0600_flip.py 1:3,2:4,1:13,1:1,2:2 12000 13000 > flip_0600.log 2>&1
echo "done $(date +%T)"
