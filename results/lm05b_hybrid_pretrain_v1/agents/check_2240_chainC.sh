#!/bin/bash
# 2026-12-29 22:35 check: heads outside layer 0 (11:15 rules), flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_2240_vars.txt (written once floor_2240.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_2240.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_2240_heads.py > heads_2240.log 2>&1
FL=$(cat heads_2240_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 22000 22889 > flip_2240.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_2240_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 22889 "$AB" 8 > ablate6_22889.log 2>&1; fi
B95=$(python3 check_2240_b095.py); RC=$?
if [ "$RC" -ne 0 ]; then echo "b095 FAIL $(date +%T) rc=$RC: the 0.95 branch is left for a manual verdict"; elif [ -n "$B95" ]; then nice -n 19 python3 check_0600_ablate6.py 22889 "$B95" 8 > ablate6_22889_b095.log 2>&1; fi
echo "b095 done $(date +%T) [$B95] rc=$RC"
echo "done $(date +%T) ablate6 [$AB]"
