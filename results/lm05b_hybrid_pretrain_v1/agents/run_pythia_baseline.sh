#!/usr/bin/env bash
# Same-compute baseline (decisions.md 2026-12-25 18:10): once the downloads and the loading tests are over, score
# Pythia-410M step14000 / step19000 / step143000 with scripts/eval_model.sh on GPU 1. Offline when the offline
# loading test loaded every task (MMLU comes from /root/autodl-tmp/eval_data), else online through hf-mirror.
cd /root/autodl-tmp/lm05b
while pgrep -f "download_pythia.py|lm05b.eval.lm_eval_wrapper" >/dev/null; do sleep 30; done
OFF=1
python3 -c "import json,sys; r=json.load(open('/root/autodl-tmp/eval/validate_offline.json')); sys.exit(1 if r.get('failed') else 0)" || OFF=0
echo "[baseline] start $(date '+%F %T') offline=$OFF"
EVAL_GPU=1 EVAL_OFFLINE=$OFF nice -n 5 bash scripts/eval_baseline_pythia.sh
rc=$?
echo "[baseline] done rc=$rc $(date '+%F %T')"
