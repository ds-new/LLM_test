#!/bin/bash
# 2026-12-31 cloze evaluation, main path (registered 12-31 08:50 decision): the official lm-eval CLI (lm_eval 0.4.13 in
# envs/lm05b_eval), --model hf, one set of settings for every model: dtype float32, trust_remote_code=True (needed by
# the lm05b export's floored GDN code; ignored by models without custom code), 0-shot, batch size 32 unless a smoke test
# passes another, default prompts and metrics, no BOS or prefix override, per-sample logs. Offline: HF_HUB_OFFLINE,
# HF_DATASETS_OFFLINE, HF_HOME and TMPDIR on the data disk. One GPU per run.
# usage: bash run_cloze_0830.sh GPU NAME MODEL_DIR [LIMIT [BATCH [TASKS]]]
#   output: /root/autodl-tmp/eval/cloze_0830/NAME/ (lm-eval's results and samples files) and NAME.log beside it
# Refuses (exit 2) if the output exists, the model folder has no config.json, GPU is not 0 or 1, the GPU is busy
# (relay_lib.py busy --brief, or any compute app on that GPU), or an lm05b export's verification JSON is missing or
# did not pass. Writes nothing else. compute-apps readings before and after go to NAME.gpu.txt.
set -u
R=/root/autodl-tmp; AG=$R/lm05b_agents; O=$R/eval/cloze_0830
GPU=$1; NAME=$2; M=$3; LIMIT=${4:-}; BS=${5:-32}
TASKS=${6:-lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,social_iqa,boolq,openbookqa}
case $GPU in 0|1) ;; *) echo "refused: GPU must be 0 or 1"; exit 2 ;; esac
case $NAME in *[!A-Za-z0-9_.-]*|'') echo "refused: bad NAME"; exit 2 ;; esac
mkdir -p "$O"
for p in "$O/$NAME" "$O/$NAME.log" "$O/$NAME.gpu.txt"; do [ -e "$p" ] && { echo "refused: $p exists"; exit 2; }; done
[ -f "$M/config.json" ] || { echo "refused: no config.json in $M"; exit 2; }
if [ -f "$M/lm05b_export.json" ]; then  # an lm05b export runs only after its verification passed
  V=$M/verify_0830.json
  [ -f "$V" ] || { echo "refused: $V missing (run verify_export_0830.py first)"; exit 2; }
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$V')).get('pass') is True else 1)" \
    || { echo "refused: $V did not pass"; exit 2; }
fi
source "$R/lm05b_env.sh" || { echo "refused: cannot source lm05b_env.sh"; exit 2; }
export TMPDIR=$R/tmp HF_HOME=$R/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_XET=1 \
  TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$TMPDIR"
q() { CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; \
      CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-gpu=index,memory.used --format=csv,noheader; }
{ q; date '+%F %T before'; } > "$O/$NAME.gpu.txt" 2>&1
used=$(CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
apps=$(CUDA_VISIBLE_DEVICES= nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c .)
{ [ -n "$used" ] && [ "$used" -le 2048 ] && [ "$apps" = 0 ]; } || { echo "refused: GPU $GPU busy (${used:-?} MiB, $apps apps)"; exit 3; }
PYTHONDONTWRITEBYTECODE=1 python3 "$AG/relay_v2/relay_lib.py" busy --brief > /dev/null 2>&1 \
  || [ "$(PYTHONDONTWRITEBYTECODE=1 python3 "$AG/relay_v2/relay_lib.py" procs --kind training | grep -c .)" = 0 ] \
  || { echo "refused: a training process is running"; exit 3; }
echo "$(date '+%F %T') start $NAME on GPU $GPU: $M (limit ${LIMIT:-none}, batch $BS)"
"$R/envs/lm05b_eval/bin/python" -m lm_eval --model hf \
  --model_args "pretrained=$M,dtype=float32,trust_remote_code=True" \
  --tasks "$TASKS" --num_fewshot 0 --batch_size "$BS" --device cuda:0 \
  --log_samples --output_path "$O/$NAME" ${LIMIT:+--limit "$LIMIT"} > "$O/$NAME.log" 2>&1 < /dev/null
rc=$?
{ q; date '+%F %T after'; } >> "$O/$NAME.gpu.txt" 2>&1
echo "$(date '+%F %T') end $NAME rc=$rc"
exit $rc
