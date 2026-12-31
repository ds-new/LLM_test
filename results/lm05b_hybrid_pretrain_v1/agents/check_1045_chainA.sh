#!/bin/bash
# 2026-12-29 10:45 check, step 20000: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 20000 19000 > ckpt_1045.log 2>&1
nice -n 19 python3 check_0940_floor.py 20000 > floor_1045.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 20000 > wq_1045.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 19000 20000 > qkchan2_1045.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 19000 20000 > qkchan_1045.log 2>&1
nice -n 19 python3 check_1045_gain23.py > gain23_1045.log 2>&1
nice -n 19 python3 check_0600_qkall.py 18000 19000 20000 > qkall_1045.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 19000 20000 > floor2_1045.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 19000 20000 > ext_1045.log 2>&1
python3 check_0200_extsum.py ext_1045.log > extsum_1045.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 20000 > diag3_1045.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_1045_sink20.py 19000 20000 > sink20_1045.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 19000 20000 > logit6_1045.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 19000 20000 > l23p19_1045.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 19000 20000 > l03p17_1045.log 2>&1
nice -n 19 python3 check_0640_qkpair.py 18000 19000 20000 > qkpair_1045.log 2>&1
echo "done $(date +%T)"
