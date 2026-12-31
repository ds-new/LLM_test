#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
while ! grep -q '^done' chainA_1010.log; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1010_flip.py 2:2,4:7,5:9,6:2,6:4,6:10,18:4,20:6,22:1 13000 14000 > flip_1010.log 2>&1
echo "done $(date +%T)"
