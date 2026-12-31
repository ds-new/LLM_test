#!/bin/bash
# 2026-12-28 02:35 check: heads outside layer 0 (11:15 rules), flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_0235_vars.txt (written once floor_0235.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_0235.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_0235_heads.py > heads_0235.log 2>&1
FL=$(cat heads_0235_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 17000 18000 > flip_0235.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_0235_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 18000 "$AB" 8 > ablate6_18000.log 2>&1; fi
echo "done $(date +%T) ablate6 [$AB]"
