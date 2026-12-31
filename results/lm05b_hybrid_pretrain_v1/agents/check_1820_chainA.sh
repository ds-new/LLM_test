#!/bin/bash
# 2026-12-28 18:20 check, step 16000: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 16000 15000 > ckpt_1820.log 2>&1
nice -n 19 python3 check_0940_floor.py 16000 > floor_1820.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 16000 > wq_1820.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 15000 16000 > qkchan2_1820.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 15000 16000 > qkchan_1820.log 2>&1
nice -n 19 python3 check_1820_gain23.py > gain23_1820.log 2>&1
nice -n 19 python3 check_0600_qkall.py 14000 15000 16000 > qkall_1820.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 15000 16000 > floor2_1820.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 15000 16000 > ext_1820.log 2>&1
python3 check_0200_extsum.py ext_1820.log > extsum_1820.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 16000 > diag3_1820.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_1820_sink20.py 15000 16000 > sink20_1820.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 15000 16000 > logit6_1820.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 15000 16000 > l23p19_1820.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 15000 16000 > l03p17_1820.log 2>&1
echo "done $(date +%T)"
