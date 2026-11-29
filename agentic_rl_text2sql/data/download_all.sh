#!/usr/bin/env bash
# One-shot data pipeline for the ARL project (run on the AutoDL machine, in the background):
#   nohup bash /root/autodl-tmp/arl/data_scripts/download_all.sh > /root/autodl-tmp/arl/state/data/download_all.out 2>&1 &
# Idempotent: re-running skips completed resources (.arl_complete.json markers) and
# resumes partial downloads. Every step writes its status to $ARL_ROOT/state/data/.
# Optional: STEPS="probe download retool spider" to run a subset; PY=/path/to/python.
set -euo pipefail

export ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
export MODELSCOPE_CACHE=${MODELSCOPE_CACHE:-$ARL_ROOT/cache/modelscope}   # keep cache off the system disk
export HF_HOME=${HF_HOME:-$ARL_ROOT/cache/hf}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python3}
STEPS=${STEPS:-"probe download retool spider"}
ST=$ARL_ROOT/state/data
mkdir -p "$ST" "$ARL_ROOT/data" "$ARL_ROOT/models" "$MODELSCOPE_CACHE"
status() { echo "$(date '+%F %T') $*" | tee -a "$ST/status.txt"; }

status "start STEPS=[$STEPS] PY=$($PY -c 'import sys;print(sys.executable)')"
df -h "$ARL_ROOT" / | tee -a "$ST/status.txt"

if ! $PY -c "import modelscope" 2>/dev/null; then
  status "installing modelscope (pip, Tsinghua mirror)"
  $PY -m pip install -q -U modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple || $PY -m pip install -q -U modelscope
fi
$PY -c "import modelscope; print('modelscope', modelscope.__version__)" | tee -a "$ST/status.txt"
modelscope download --help > "$ST/modelscope_download_help.txt" 2>&1 || true   # record actual CLI flags

for s in $STEPS; do
  case $s in
    probe)
      status "probe core (remote file listings)"
      $PY "$SCRIPT_DIR/download.py" probe core || status "probe had failures (see $ST/probe_*.json)"
      ;;
    download)
      status "download core"
      $PY "$SCRIPT_DIR/download.py" download core
      status "download core OK"
      ;;
    retool)
      status "prep_retool"
      AIME=$ARL_ROOT/data/raw/aime_2024_ai-modelscope
      [ -f "$AIME/.arl_complete.json" ] || AIME=$ARL_ROOT/data/raw/aime_2024_h4
      $PY "$SCRIPT_DIR/prep_retool.py" \
        --dapo-src "$ARL_ROOT/data/raw/DAPO-Math-17k-Processed" \
        --aime-src "$AIME" \
        --sft-src  "$ARL_ROOT/data/raw/ReTool-SFT" \
        --out-dir  "$ARL_ROOT/data/retool"
      status "prep_retool OK"
      ;;
    spider)
      status "extract + clean spider (source ${SPIDER_SRC:-spider_ms})"
      $PY "$SCRIPT_DIR/download.py" extract-spider --from "${SPIDER_SRC:-spider_ms}"
      SRC_DIR=$ARL_ROOT/data/spider_raw/${SPIDER_SRC:-spider_ms}
      [ -d "$SRC_DIR" ] || SRC_DIR=$($PY -c "import sys;sys.path.insert(0,'$SCRIPT_DIR');import download as d;print(d.RESOURCES['${SPIDER_SRC:-spider_ms}']['dir'])")
      $PY "$SCRIPT_DIR/prep_spider.py" --spider-dir "$SRC_DIR" --out-dir "$ARL_ROOT/data/spider_clean"
      status "prep_spider OK -> $ARL_ROOT/data/spider_clean/CLEAN_REPORT.md"
      ;;
    *) status "unknown step $s"; exit 2;;
  esac
done
df -h "$ARL_ROOT" | tee -a "$ST/status.txt"
status "ALL DONE"
touch "$ST/DONE"
