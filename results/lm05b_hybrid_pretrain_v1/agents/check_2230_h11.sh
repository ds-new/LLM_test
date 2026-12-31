#!/bin/bash
# 2026-12-29 00:25, red-team item 1 of the 22:30 check (redteam/rt_check_2230.md): at the table's three decimals head 11's
# floored share plus its largest 1000-step rise is 0.928 + 0.022 = 0.950, so the 07:05 rule (2) runs its single-head
# baselines at step 17000 (same script, same 8 windows as the h0/h5 baselines of chain C).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_0600_ablate6.py 17000 floorall_h11,zero_h11 8 > ablate6_17000_h11.log 2>&1
rc=$?
echo "done $(date +%T) rc $rc"
