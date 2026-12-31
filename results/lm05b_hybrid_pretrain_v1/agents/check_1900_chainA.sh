#!/bin/bash
# 2026-12-29 18:56 check, step 22000: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 22000 21000 > ckpt_1900.log 2>&1
nice -n 19 python3 check_0940_floor.py 22000 > floor_1900.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 22000 > wq_1900.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 21000 22000 > qkchan2_1900.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 21000 22000 > qkchan_1900.log 2>&1
nice -n 19 python3 check_1900_gain23.py > gain23_1900.log 2>&1
nice -n 19 python3 check_0600_qkall.py 20000 21000 22000 > qkall_1900.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 21000 22000 > floor2_1900.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 21000 22000 > ext_1900.log 2>&1
python3 check_0200_extsum.py ext_1900.log > extsum_1900.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 22000 > diag3_1900.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_1900_sink20.py 21000 22000 > sink20_1900.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 21000 22000 > logit6_1900.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 21000 22000 > l23p19_1900.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 21000 22000 > l03p17_1900.log 2>&1
nice -n 19 python3 check_0640_qkpair.py 20000 21000 22000 > qkpair_1900.log 2>&1
echo "done $(date +%T)"
