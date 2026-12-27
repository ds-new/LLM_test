#!/usr/bin/env bash
# Decision agent, 2026-12-25 15:40 (user: "开始训练"): start the tiny P0+P1 ablations as soon as the five sources that
# configs/data/ablation_mix.yaml reads reach their abl targets, instead of after the whole first pass. zh score4 and the
# annealing code are not in the ablation mix; lane B goes on preparing them (and then lean60) while the ablations train.
#   1. code: one 0.9 GB batch made of the tokenizer-sample files already on disk (no download; abl target 0.25B).
#      Lane B's bash (LANEB) is paused while this runs so it cannot reach the same output; its running zh score4
#      fetch is a separate process and goes on. Lane B is resumed on exit, whatever happens.
#   2. wait for lane A's wiki fetch and the GPU-1 bench, freeze meta_abl.json for the five sources, touch
#      ABL_DATA_READY: pipeline.sh then starts the FinePhrase fetch for a14 and the tiny queue within a minute.
set -uo pipefail
source /root/autodl-tmp/lm05b_env.sh
cd /root/autodl-tmp/lm05b
A=/root/autodl-tmp/lm05b_agents; L=/root/autodl-tmp/logs; OUT=/root/autodl-tmp/data/tok
LANEB=${LANEB:-26440}; LANEB_PARENT=${LANEB_PARENT:-26434}
note() { echo "- $(date '+%F %T') abl_start: $*" | tee -a "$A/decisions.md"; }
tokens() { python -c "import json,sys
try: print(int(json.load(open(sys.argv[1] + '/progress.json'))['outputs'][sys.argv[1]]['tokens']))
except Exception: print(0)" "$1"; }
running() { pgrep -f -- "--out $1( |\$)" > /dev/null; }

if [ "$(tokens $OUT/code)" -lt 250000000 ] && ! running $OUT/code; then
  if [ "$(ps -o ppid= -p "$LANEB" 2>/dev/null | tr -d ' ')" = "$LANEB_PARENT" ] && kill -STOP "$LANEB" 2>/dev/null; then
    trap 'kill -CONT $LANEB 2>/dev/null' EXIT
    note "lane B bash ($LANEB) paused while code is tokenized; its zh score4 fetch keeps running"
  fi
  note "code: tokenizing the tokenizer-sample files already on disk (batch 0.9 GB, target 0.25B tokens)"
  python -m lm05b.data.fetch prepare --tokenizer /root/autodl-tmp/tokenizer --raw /root/autodl-tmp/raw \
    --workers 4 --tok_threads 2 --batch_bytes 0.9e9 --hub hf --repo OpenCoder-LLM/opc-fineweb-code-corpus \
    --path data --out $OUT/code --target_tokens 0.25e9 >> $L/prepare_code_early.log 2>&1
  rc=$?
  kill -CONT "$LANEB" 2>/dev/null; trap - EXIT
  note "code fetch rc=$rc, $(tokens $OUT/code) tokens; lane B resumed"
fi

note "waiting for code >= 0.25B and wiki >= 0.15B tokens (no fetch writing either)"
while :; do
  c=$(tokens $OUT/code); w=$(tokens $OUT/wiki)
  if [ "$c" -ge 250000000 ] && [ "$w" -ge 150000000 ] && ! running $OUT/code && ! running $OUT/wiki; then break; fi
  sleep 30
done
while pgrep -f "lm05b.tools.bench" > /dev/null; do sleep 10; done
for s in fineweb_edu zh_fineweb_edu code finemath wiki; do
  d=$OUT/$s
  [ -f $d/meta_abl.json ] || { cp $d/meta.json $d/meta_abl.json && echo "[abl_start] froze $d/meta_abl.json"; }
done
note "ablation data frozen early: fineweb_edu $(tokens $OUT/fineweb_edu), zh_fineweb_edu $(tokens $OUT/zh_fineweb_edu), code $(tokens $OUT/code), finemath $(tokens $OUT/finemath), wiki $(tokens $OUT/wiki) tokens; touching ABL_DATA_READY"
touch $A/ABL_DATA_READY
