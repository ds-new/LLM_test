#!/bin/bash
# 2026-12-28 22:30 check: heads outside layer 0 (11:15 rules), flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_2230_vars.txt (written once floor_2230.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_2230.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_2230_heads.py > heads_2230.log 2>&1
FL=$(cat heads_2230_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 16000 17000 > flip_2230.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_2230_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 17000 "$AB" 8 > ablate6_17000.log 2>&1; fi
echo "done $(date +%T) ablate6 [$AB]"
