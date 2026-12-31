#!/bin/bash
# 2026-12-29 22:35 check, step 22889: checkpoint reads (items 4-5), same order as check_1415_chainA.sh. nice 19, 3 threads.
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 22889 22000 > ckpt_2240.log 2>&1
nice -n 19 python3 check_0940_floor.py 22889 > floor_2240.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 22889 > wq_2240.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 22000 22889 > qkchan2_2240.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 22000 22889 > qkchan_2240.log 2>&1
nice -n 19 python3 check_2240_gain23.py > gain23_2240.log 2>&1
nice -n 19 python3 check_2240_qkall.py 21000 22000 22889 > qkall_2240.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 22000 22889 > floor2_2240.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 22000 22889 > ext_2240.log 2>&1
python3 check_0200_extsum.py ext_2240.log > extsum_2240.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 22889 > diag3_2240.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_2240_sink20.py 22000 22889 > sink20_2240.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 22000 22889 > logit6_2240.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 19 22000 22889 > l23p19_2240.log 2>&1
nice -n 19 python3 check_0200_l23.py 3 17 22000 22889 > l03p17_2240.log 2>&1
nice -n 19 python3 check_0640_qkpair.py 21000 22000 22889 > qkpair_2240.log 2>&1
echo "done $(date +%T)"
