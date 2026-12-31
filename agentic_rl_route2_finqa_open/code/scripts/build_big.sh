#!/bin/bash
# build_big.sh -- H-r2-27 (deviation 16): hold-out split, regrouping and the big SFT demonstration files (CPU only, train split only)
source /root/arl_env/activate.sh >/dev/null 2>&1
R2=/root/autodl-tmp/arl/r2; cd $R2/finrl_full || exit 1
date '+START %F %T'
nice -n 19 python fin_bigsft.py build --data-dir $R2/data/finqa_open --pages $R2/data/finqa_open/pages.jsonl --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507 --holdout 0.30 --regroup 3 --seed 0 --harvest-mix $R2/data/finqa_open/sft_mix_k3.jsonl --out-dir $R2/data/finqa_open
echo "rc=$?"; date '+END %F %T'
