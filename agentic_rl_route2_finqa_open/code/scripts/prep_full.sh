#!/bin/bash
# prep_full.sh -- CPU only: (1) check that the new fin_sft.py reproduces the existing short-style file byte for byte,
# (2) build the full-reasoning demonstrations sft_tok_full_k3.jsonl. Does not create the READY marker.
source /root/arl_env/activate.sh
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
R2=/root/autodl-tmp/arl/r2; D=$R2/data/finqa_open; M=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507
cd $R2/finrl_full || exit 2
mkdir -p /tmp/prep_check
date '+START %T'
nice -n 19 python3 fin_sft.py prepare --data $D/train_k3.jsonl --pages $D/pages.jsonl --model $M --out /tmp/prep_check/sft_tok_k3.jsonl > /tmp/prep_check/short.log 2>&1
echo SHORT_RC=$?
md5sum $D/sft_tok_k3.jsonl /tmp/prep_check/sft_tok_k3.jsonl
cmp -s $D/sft_tok_k3.jsonl /tmp/prep_check/sft_tok_k3.jsonl && echo SHORT_IDENTICAL || echo SHORT_DIFFERS
date '+MID %T'
nice -n 19 python3 fin_sft.py prepare --data $D/train_k3.jsonl --pages $D/pages.jsonl --model $M --out $D/sft_tok_full_k3.jsonl --thought-style full > /tmp/prep_check/full.log 2>&1
echo FULL_RC=$?
tail -c 3000 /tmp/prep_check/full.log
date '+END %T'
