#!/bin/bash
# 2026-12-30 01:40 check: the 201-document reference scoring of the 12-30 00:55 decision (3), CPU only, one model at a time:
# DataDecide-300M final (the registered reference) and DataDecide-530M final (the registered upper bound, descriptive), each
# with check_0140_dd201.py (CUDA_VISIBLE_DEVICES empty, nice 19, 3 threads). compute-apps is read into files before the
# first model, about a minute into it, and after each model. Writes only dd201_0140_*.json and gpu_dd201_*_0140.txt.
cd /root/autodl-tmp/lm05b_agents || exit 1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
R=/root/autodl-tmp/models/refs
gpu() { { date '+%F %T'; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "$1" 2>&1; }
echo "start $(date '+%F %T')"
gpu gpu_dd201_before_0140.txt
(sleep 60; gpu gpu_dd201_during_0140.txt) &
for d in datadecide-fwedu-300m_step45787 datadecide-fwedu-530m_step57776; do
  echo "== $d start $(date '+%F %T')"
  nice -n 19 "$PY" -I check_0140_dd201.py "$R/$d"
  echo "== $d exit $? $(date '+%F %T')"
  gpu "gpu_dd201_after_${d#datadecide-fwedu-}_0140.txt"
done
wait
echo "done $(date '+%F %T')"
