#!/bin/bash
# arl_eval CPU-only conversion check (no GPU, <=6 cores). Logs/results in state/eval/conv_test/.
# 1) sft_dist iter44 -> HF, compare bit-for-bit with slime's own --save-hf export (sft_hf) + transformers CPU load
# 2) retool_rl_smoke iter19 -> HF, names/shapes vs base, must differ from base
# Removes its own temporary HF outputs at the end.
set -u
source /root/arl_env/activate.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
A=/root/autodl-tmp/arl; K=$A/evalkit; O=$A/state/eval/conv_test; T=$K/tmp
SLIME_DIR=/root/arl_env/src/slime; export SLIME_DIR
export PYTHONPATH="/root/arl_env/src/Megatron-LM:$SLIME_DIR${PYTHONPATH:+:$PYTHONPATH}"
BASE=$A/models/Qwen3-4B-Instruct-2507
mkdir -p $O $T
CPUS=${CPUS:-26-31}
run() { taskset -c $CPUS nice -n 10 "$@"; }
echo "start $(date -Is)" > $O/status
t=$(date +%s)
run python $K/dist2hf.py --input-dir $A/ckpt/retool_sft/sft_dist/iter_0000044 --output-dir $T/sft44_hf --origin-hf-dir $BASE --force > $O/convert_sft44.log 2>&1
echo "convert_sft44 rc=$? $(( $(date +%s) - t ))s" >> $O/status; du -sh $T/sft44_hf >> $O/status
t=$(date +%s)
run python $K/check_convert.py --converted $T/sft44_hf --base $BASE --same-as $A/ckpt/retool_sft/sft_hf --transformers-load --out $O/check_sft44.json > $O/check_sft44.log 2>&1
echo "check_sft44 rc=$? $(( $(date +%s) - t ))s" >> $O/status
rm -rf $T/sft44_hf
t=$(date +%s)
run python $K/dist2hf.py --input-dir $A/ckpt/retool_rl_smoke/dist/iter_0000019 --output-dir $T/rl19_hf --origin-hf-dir $BASE --force > $O/convert_rl19.log 2>&1
echo "convert_rl19 rc=$? $(( $(date +%s) - t ))s" >> $O/status
t=$(date +%s)
run python $K/check_convert.py --converted $T/rl19_hf --base $BASE --out $O/check_rl19.json > $O/check_rl19.log 2>&1
echo "check_rl19 rc=$? $(( $(date +%s) - t ))s" >> $O/status
rm -rf $T/rl19_hf
echo "done $(date -Is)" >> $O/status
