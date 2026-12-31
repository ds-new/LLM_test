#!/bin/bash
# After chain C: the DataDecide hf_olmo -> Llama converter checks on CPU (eval venv; nothing written, no repo code run).
cd /root/autodl-tmp/lm05b_agents
export OMP_NUM_THREADS=3
while ! grep -q '^done' chainC_1415.log 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python -I check_1415_ddconv.py > ddconv_1415.log 2>&1
echo "done $(date +%T)"
