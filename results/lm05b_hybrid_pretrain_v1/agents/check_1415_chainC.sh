#!/bin/bash
# After chain A: the outside-layer-0 flags under the 11:15 rules, the flip analysis for flagged heads, and the single-head
# baseline (check_0600_ablate6.py) for the layer-0 heads named in ab6_1415_vars.txt (written once floor_1415.log is read).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainA_1415.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 python3 check_1415_heads.py > heads_1415.log 2>&1
FL=$(cat heads_1415_flags.txt 2>/dev/null)
if [ -n "$FL" ]; then nice -n 19 python3 check_1010_flip.py "$FL" 14000 15000 > flip_1415.log 2>&1; fi
echo "flip done $(date +%T) flags [$FL]"
AB=$(cat ab6_1415_vars.txt 2>/dev/null)
if [ -n "$AB" ]; then nice -n 19 python3 check_0600_ablate6.py 15000 "$AB" 8 > ablate6_15000.log 2>&1; fi
echo "done $(date +%T) ablate6 [$AB]"
