#!/bin/bash
# offline checks on the full data (CPU, nice 19): scripted policies + token lengths with the real tokenizer
cd /root/autodl-tmp/arl/r2/finrl
PY=/root/arl_env/mamba/envs/slime/bin/python
O=/root/autodl-tmp/arl/r2/data/finqa_open
P=/root/autodl-tmp/arl/r2/data/probe
TOK=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/tokenizer.json
echo "[$(date +%T)] policies k3"; nice -n 19 $PY -u -B fin_policies.py --data $O/train_k3.jsonl --pages $O/pages.jsonl --n 150 --out $P/policies_k3.json > /dev/null
echo "[$(date +%T)] policies k1"; nice -n 19 $PY -u -B fin_policies.py --data $O/train_k1.jsonl --pages $O/pages.jsonl --n 300 --out $P/policies_k1.json > /dev/null
echo "[$(date +%T)] tok k3"; nice -n 19 $PY -u -B fin_tokstats.py --data $O/train_k3.jsonl --pages $O/pages.jsonl --tokenizer $TOK --n 300 --out $P/tok_k3.json > /dev/null
echo "[$(date +%T)] tok k1"; nice -n 19 $PY -u -B fin_tokstats.py --data $O/train_k1.jsonl --pages $O/pages.jsonl --tokenizer $TOK --n 300 --out $P/tok_k1.json > /dev/null
echo "[$(date +%T)] DONE"
