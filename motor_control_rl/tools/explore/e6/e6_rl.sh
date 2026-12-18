#!/bin/bash
# E6 (exploratory, train split only): C-hi, lr 3e-5, 50 steps from pi_SFT v3 (r2-sft3/v3/merged), natural finish
# (final checkpoint + adapter export). Same seed and task order as E5b. run_explore reports a natural exit as "failed": expected.
S=/root/autodl-tmp/r2-sft3/v3; X=/root/autodl-tmp/r2-sft3/e6; mkdir -p $X/state
ln -sfn /root/autodl-tmp/r2-sft3/tools $X/tools; ln -sfn $S/merged $X/merged; ln -sfn $S/data $X/data
date -u +%FT%TZ > $X/state/RL_STARTED
ROOT=$X LR=3e-5 RL_TOTAL=50 RL_TIMEOUT_MIN=220 bash $X/tools/run_explore.sh rl-hi --rl-steps 1000
echo "run_explore rc=$? (non-zero is expected on a natural finish)"
ls $X/runs/rl-hi 2>&1 | tr '\n' ' '; echo
ls -la $X/runs/rl-hi/final_adapter 2>&1 | tail -n 3
set +u; source /root/autodl-tmp/r2-env61.sh >/dev/null 2>&1
python /root/autodl-tmp/r2base-prep/r2_to_wandb.py $X/runs/rl-hi explore-C-hi-lr3e-5-50-v3start $X/wandb || echo "wandb export failed"
date -u +%FT%TZ > $X/state/RL_ENDED
