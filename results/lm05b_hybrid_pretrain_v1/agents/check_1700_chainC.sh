#!/bin/bash
# 2026-12-28 17:00: paired q/k-norm order test on all 32 clean documents, after chain B ends. CPU only, nice 19, 3 threads.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
cd /root/autodl-tmp/lm05b_agents || exit 1
while pgrep -f check_1600_chainB.sh > /dev/null; do sleep 10; done
R=/root/autodl-tmp/models/refs
echo "== qk start $(date '+%F %T')"
nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python -I check_1700_qknorm_order.py $R/osr001-0.4b-dclm_iter6000 $R/osr001-0.4b-dclm_iter8000 $R/osr001-0.4b-nemotron-hq_iter6000 $R/osr001-0.4b-nemotron-hq_iter8000
echo "== qk exit $? $(date '+%F %T')"
