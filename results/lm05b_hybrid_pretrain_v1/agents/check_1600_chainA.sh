#!/bin/bash
# 2026-12-28 16:25: DataDecide final checkpoints (user approval 16:01), conversion check and bits/byte on the
# 32 clean documents with check_1415_ddconv.py (our own converter; nothing saved). One CPU job, nice 19, 3 threads.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
cd /root/autodl-tmp/lm05b_agents || exit 1
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
R=/root/autodl-tmp/models/refs
for d in datadecide-fwedu-300m_step45787 datadecide-fwedu-530m_step57776; do
  echo "== ddconv $d start $(date '+%F %T')"
  nice -n 19 $PY -I check_1415_ddconv.py $R/$d
  echo "== ddconv $d exit $? $(date '+%F %T')"
done
echo "== chainA end $(date '+%F %T')"
