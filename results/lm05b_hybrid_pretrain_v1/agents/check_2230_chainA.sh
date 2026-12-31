#!/bin/bash
# 2026-12-28 22:30 check, step 17000: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 17000 16000 > ckpt_2230.log 2>&1
nice -n 19 python3 check_0940_floor.py 17000 > floor_2230.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 17000 > wq_2230.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 16000 17000 > qkchan2_2230.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 16000 17000 > qkchan_2230.log 2>&1
nice -n 19 python3 check_2230_gain23.py > gain23_2230.log 2>&1
nice -n 19 python3 check_0600_qkall.py 15000 16000 17000 > qkall_2230.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 16000 17000 > floor2_2230.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 16000 17000 > ext_2230.log 2>&1
python3 check_0200_extsum.py ext_2230.log > extsum_2230.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 17000 > diag3_2230.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_2230_sink20.py 16000 17000 > sink20_2230.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 16000 17000 > logit6_2230.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 16000 17000 > l23p19_2230.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 16000 17000 > l03p17_2230.log 2>&1
echo "done $(date +%T)"
