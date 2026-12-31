#!/bin/bash
cd /root/autodl-tmp/lm05b_agents
echo "start $(date +%T)"
nice -n 19 python3 check_1340_ckpt.py 13000 12000 > ckpt_0600.log 2>&1
nice -n 19 python3 check_0940_floor.py 13000 > floor_0600.log 2>&1
nice -n 19 python3 check_1750_wq.py 13000 > wq_0600.log 2>&1
nice -n 19 python3 check_2155_qkchan2.py 12000 13000 > qkchan2_0600.log 2>&1
nice -n 19 python3 check_2155_qkchan.py 12000 13000 > qkchan_0600.log 2>&1
nice -n 19 python3 check_0600_gain23.py > gain23_0600.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_0200_floor2.py 7671 12000 13000 > floor2_0600.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_1750_ext_diag.py 12000 13000 > ext_0600.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_2155_diag3.py 13000 > diag3_0600.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_0600_sink20.py 12000 13000 > sink20_0600.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_2155_l03.py 3 117 12000 13000 > l03_0600.log 2>&1
echo "l03 done $(date +%T)"
nice -n 19 python3 check_0200_l23.py 23 15 12000 13000 > l23_0600.log 2>&1
echo "done $(date +%T)"
