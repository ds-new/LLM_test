#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 15000 14000 > ckpt_1415.log 2>&1
nice -n 19 python3 check_0940_floor.py 15000 > floor_1415.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 15000 > wq_1415.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 14000 15000 > qkchan2_1415.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 14000 15000 > qkchan_1415.log 2>&1
nice -n 19 python3 check_1415_gain23.py > gain23_1415.log 2>&1
nice -n 19 python3 check_0600_qkall.py 13000 14000 15000 > qkall_1415.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 14000 15000 > floor2_1415.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 14000 15000 > ext_1415.log 2>&1
python3 check_0200_extsum.py ext_1415.log > extsum_1415.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 15000 > diag3_1415.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_1415_sink20.py 14000 15000 > sink20_1415.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 14000 15000 > logit6_1415.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 14000 15000 > l23p19_1415.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 14000 15000 > l03p17_1415.log 2>&1
echo "done $(date +%T)"
