#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 14000 13000 > ckpt_1010.log 2>&1
nice -n 19 python3 check_0940_floor.py 14000 > floor_1010.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_1750_wq.py 14000 > wq_1010.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 13000 14000 > qkchan2_1010.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 13000 14000 > qkchan_1010.log 2>&1
nice -n 19 python3 check_1010_gain23.py > gain23_1010.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 13000 14000 > floor2_1010.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 13000 14000 > ext_1010.log 2>&1
python3 check_0200_extsum.py ext_1010.log > extsum_1010.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 14000 > diag3_1010.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_1010_sink20.py 13000 14000 > sink20_1010.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_0850_logit6.py 13000 14000 > logit6_1010.log 2>&1
echo "done $(date +%T)"
