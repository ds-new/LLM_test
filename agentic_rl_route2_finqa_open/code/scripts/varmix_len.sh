#!/bin/bash
# control data set: mixed episode lengths + transient faults, NO page-id-error demonstrations (EVAL_PLAN dev. 16 suppl. 5)
set -u
R2=/root/autodl-tmp/arl/r2; D=$R2/data/finqa_open; O=$D/len_only; HF=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507
PY=/root/arl_env/mamba/envs/slime/bin/python
mkdir -p $O
for f in big_sftpart_k3.jsonl big_rlpart_k3.jsonl big_rlpart_x4_k3.jsonl sft_tok_big_harvest_k3.jsonl; do
  [ -e $O/$f ] || ln -s $D/$f $O/$f
done
cd $R2/finrl_full
md5sum $D/sft_big_var_mix.jsonl > $O/improved_md5_before.txt
$PY fin_bigsft.py varmix --data-dir $D --pages $D/pages.jsonl --out-dir $O --model $HF --replay $D/sft_tok_replay_533.jsonl \
  --fault-p 0.05 --param-p 0 --pre-frac 0.5 --param-styles 'wf_bad_num=1,bad_num=1,dash=1,co_dash=1'
echo "rc=$?"
md5sum -c $O/improved_md5_before.txt
wc -l $O/sft_big_var_mix.jsonl $D/sft_big_var_mix.jsonl
