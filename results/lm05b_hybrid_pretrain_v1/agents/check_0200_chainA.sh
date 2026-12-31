#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 12000 11000 > ckpt_0200.log 2>&1
nice -n 19 python3 check_0940_floor.py 12000 > floor_0200.log 2>&1
nice -n 19 python3 check_1750_wq.py 12000 > wq_0200.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 11000 12000 > qkchan2_0200.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 11000 12000 > qkchan_0200.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 11000 12000 > floor2_0200.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 11000 12000 > ext_0200.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 12000 > diag3_0200.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_0200_sink20.py 11000 12000 > sink20_0200.log 2>&1
echo "done $(date +%T)"

