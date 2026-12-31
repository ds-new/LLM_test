#!/bin/bash
# 2026-12-28 16:50: open-sci-ref 0.4B sanity check with their own modeling code under transformers 4.49.0
# (user consent 16:01; red-team read redteam/rt_osr_code_1600.md: no blocker). One folder per process, CPU only,
# module cache cleared before each run, nice 19, 3 threads.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
cd /root/autodl-tmp/lm05b_agents || exit 1
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
R=/root/autodl-tmp/models/refs
for d in osr001-0.4b-dclm_iter6000 osr001-0.4b-dclm_iter8000 osr001-0.4b-nemotron-hq_iter6000 osr001-0.4b-nemotron-hq_iter8000; do
  rm -rf /root/autodl-tmp/lm05b_agents/hf_modules_osr
  echo "== osr $d start $(date '+%F %T')"
  nice -n 19 $PY -I check_1600_osr_sanity.py $R/$d --tf /root/autodl-tmp/envs/osr_tf449 --out /root/autodl-tmp/lm05b_agents/osr_sanity_1600_$d.json
  echo "== osr $d exit $? $(date '+%F %T')"
done
rm -rf /root/autodl-tmp/lm05b_agents/hf_modules_osr
echo "== chainB end $(date '+%F %T')"
