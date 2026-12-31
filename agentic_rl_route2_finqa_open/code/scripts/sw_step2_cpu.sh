#!/bin/bash
# sw_step2_cpu.sh -- ScienceWorld step 2, CPU-only checks: SFT token data + DRY runs of the launchers
source /root/arl_env/activate.sh >/dev/null 2>&1
R2=/root/autodl-tmp/arl/r2; cd $R2/swrl || exit 1
date '+START %T'
nice -n 19 python3 sw_sft.py --demos $R2/data/sw/sw_demos.jsonl --out $R2/data/sw/sw_sft_tok.jsonl --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507; echo "sft rc=$?"
echo '== DRY rl T'; DRY=1 MODE=smoke bash run_swrl.sh 2>&1 | tail -6 | cut -c1-1500; echo "rc=$?"
echo '== DRY rl S'; DRY=1 MODE=smoke CREDIT=step bash run_swrl.sh 2>&1 | grep -o 'step_slime[.a-z_]*\|sw_generate[.a-z_]*\|sw_rewards[.a-z_]*\|--workers [0-9]* --fast 1' | sort | uniq -c
echo '== DRY sft'; DRY=1 MODE=smoke bash run_swsft.sh 2>&1 | grep -o 'sw_sft_tok.jsonl\|--num-rollout [0-9]*\|--workers [0-9]* --fast 1\|sft_rollout[.a-z_]*' | sort | uniq -c
echo '== DRY posteval'; DRY=1 MODELS="base=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507" bash posteval_sw.sh 2>&1 | tail -6 | cut -c1-400
date '+END %T'
