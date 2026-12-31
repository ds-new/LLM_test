#!/bin/bash
# 2026-12-29 06:40 check: heads outside layer 0 (11:15 rules), flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_0640_vars.txt (written once floor_0640.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_0640.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0640_heads.py > heads_0640.log 2>&1
FL=$(cat heads_0640_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 18000 19000 > flip_0640.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_0640_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 19000 "$AB" 8 > ablate6_19000.log 2>&1; fi
B95=$(python3 check_0640_b095.py)
if [ -n "$B95" ]; then nice -n 19 python3 check_0600_ablate6.py 19000 "$B95" 8 > ablate6_19000_b095.log 2>&1; fi
echo "b095 done $(date +%T) [$B95]"
echo "done $(date +%T) ablate6 [$AB]"
