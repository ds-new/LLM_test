#!/usr/bin/env bash
# Data agent: pass 1 (ablation data, frozen as meta_abl.json), then pass 2 (lean60, 15B tokens).
# Both passes resume where they stopped, so rerunning this script after a failure continues the work.
set -euo pipefail
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
export SAMPLE_CHARS=${SAMPLE_CHARS:-1.5e9}   # tokenizer sample: 1.5B chars (3B needed >180 GB RAM: Chinese runs are long unique pre-tokens)
A=/root/autodl-tmp/lm05b_agents
date +"[data] start %F %T"
PRESET=abl bash scripts/prepare_data.sh
date +"[data] abl pass done %F %T"; touch $A/ABL_DATA_READY
PRESET=lean60 bash scripts/prepare_data.sh
date +"[data] lean60 pass done %F %T"; touch $A/LEAN60_DATA_READY
