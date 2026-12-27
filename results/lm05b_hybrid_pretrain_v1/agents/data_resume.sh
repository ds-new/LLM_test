#!/usr/bin/env bash
# Data agent, 2026-12-25 14:50. Lane B of the abl pass died at its first request (a read timeout on ModelScope's
# listing API; fetch.py had no retry there). Patch 7 adds the retries; this script reruns lane B alone while lane A
# of the original pass finishes. That pass then ends with "lane failed" (it still counts the old lane B), so once
# both are done this script reruns run_data.sh: both lanes resume (already complete), meta_abl.json is frozen,
# ABL_DATA_READY appears (pipeline.sh starts the ablations) and the lean60 pass follows.
set -uo pipefail
A=/root/autodl-tmp/lm05b_agents
L=/root/autodl-tmp/logs
OLD=${1:?pid of the original run_data.sh}
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
note() { echo "- $(date '+%F %T') 数据：$*" | tee -a "$A/decisions.md"; }
note "lane B 单独重跑（LANES=b）；原第一遍继续跑 lane A"
if ! PRESET=abl LANES=b bash scripts/prepare_data.sh; then
  note "lane B 重跑仍失败，停在这里等下一次检查"; exit 1
fi
note "lane B 重跑完成；等原第一遍（pid $OLD）跑完 lane A"
while kill -0 "$OLD" 2>/dev/null; do sleep 30; done
note "原第一遍已结束；重跑 run_data.sh（续跑 → 冻结 meta_abl.json → ABL_DATA_READY → lean60）"
exec bash "$A/run_data.sh" >> "$L/data_main.log" 2>&1
