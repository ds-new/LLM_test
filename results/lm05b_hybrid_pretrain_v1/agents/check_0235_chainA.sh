#!/bin/bash
# 2026-12-28 02:35 check, step 18000: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 18000 17000 > ckpt_0235.log 2>&1
nice -n 19 python3 check_0940_floor.py 18000 > floor_0235.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 18000 > wq_0235.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 17000 18000 > qkchan2_0235.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 17000 18000 > qkchan_0235.log 2>&1
nice -n 19 python3 check_0235_gain23.py > gain23_0235.log 2>&1
nice -n 19 python3 check_0600_qkall.py 16000 17000 18000 > qkall_0235.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 17000 18000 > floor2_0235.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 17000 18000 > ext_0235.log 2>&1
python3 check_0200_extsum.py ext_0235.log > extsum_0235.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 18000 > diag3_0235.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_0235_sink20.py 17000 18000 > sink20_0235.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 17000 18000 > logit6_0235.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 17000 18000 > l23p19_0235.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 17000 18000 > l03p17_0235.log 2>&1
echo "done $(date +%T)"
