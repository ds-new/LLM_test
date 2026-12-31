#!/usr/bin/env bash
# Resume stage 1 after the 2026-12-26 red-team restart (revised 12-27 01:30; deployed 12-27 08:05 from step_00007671): decay cap 620 + log-decay floor -20 (main_hybrid_acap.yaml) + z-loss 1e-4.
# No data gate or smoke test (data and run unchanged since the 06:31 restart); KEEP on the last checkpoint at the end.
#   NGPU=2 nohup setsid bash scripts/launch_stage1_v3.sh > /root/autodl-tmp/logs/stage1_launch3.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=configs/model/main_hybrid_acap.yaml
TRAIN=configs/train/a800x2_stage1.yaml
DATA=configs/data/stage1_mix_en55.yaml
bash scripts/run_train.sh "$MODEL" "$TRAIN" "$DATA" --set z_loss=1e-4
STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  python -m lm05b.tools.keep_ckpt --train "$TRAIN" --note "stage-1 end: anneal branch point, continue from here"
fi
exit $STATUS
