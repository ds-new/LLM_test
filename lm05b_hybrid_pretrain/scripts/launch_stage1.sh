#!/usr/bin/env bash
# Stage 1 behind its two gates, then a KEEP mark on its last checkpoint:
#  1. data: no stage-1 source may be read more than MAX_EPOCHS times for the stage's train_tokens (a source that
#     is still downloading would otherwise just be repeated: the web code had 0.31B of 1.8B tokens on 2026-12-25);
#  2. a 60-step smoke test of the exact configs on the same GPUs (scripts/smoke_test.sh); SKIP_SMOKE=1 skips it;
#  3. scripts/run_train.sh (auto-retry from the newest checkpoint);
#  4. when the stage finishes, its last checkpoint is marked KEEP: checkpoint retention never prunes it or strips its
#     optim.pt, so the anneal branches from it and the stable phase can be continued from it later with more tokens.
#   NGPU=2 bash scripts/launch_stage1.sh [MODEL] [TRAIN] [DATA]
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-configs/model/main_hybrid.yaml}
TRAIN=${2:-configs/train/a800x2_stage1.yaml}
DATA=${3:-configs/data/stage1_mix.yaml}
python -m lm05b.tools.check_data --data "$DATA" --train "$TRAIN" --max_epochs "${MAX_EPOCHS:-2.5}" \
  || { echo "[stage1] data gate failed: not starting"; exit 1; }
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  bash scripts/smoke_test.sh "$MODEL" "$TRAIN" "$DATA" || { echo "[stage1] smoke test failed: not starting"; exit 1; }
fi
bash scripts/run_train.sh "$MODEL" "$TRAIN" "$DATA"
STATUS=$?
if [ "$STATUS" -eq 0 ]; then
  python -m lm05b.tools.keep_ckpt --train "$TRAIN" --note "stage-1 end: anneal branch point, continue from here"
fi
exit "$STATUS"
