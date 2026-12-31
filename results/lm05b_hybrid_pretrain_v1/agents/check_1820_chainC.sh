#!/bin/bash
# 2026-12-28 18:20 check: heads outside layer 0 (11:15 rules), flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_1820_vars.txt (written once floor_1820.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_1820.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1820_heads.py > heads_1820.log 2>&1
FL=$(cat heads_1820_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 15000 16000 > flip_1820.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_1820_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 16000 "$AB" 8 > ablate6_16000.log 2>&1; fi
echo "done $(date +%T) ablate6 [$AB]"
