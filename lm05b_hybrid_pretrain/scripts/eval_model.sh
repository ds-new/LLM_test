#!/usr/bin/env bash
# The small-model evaluation of one model, the same for an lm05b checkpoint and a Hugging Face model:
#  - BPB on the decoded validation text of the five domains (lm05b.eval.bpb_text), comparable across tokenizers;
#  - the cloze suite through lm-evaluation-harness (lm05b.eval.lm_eval_wrapper) with the DataDecide proxies.
#   bash scripts/eval_model.sh ckpt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612 OUT_PREFIX
#   bash scripts/eval_model.sh hf /root/autodl-tmp/models/pythia-410m/step19000 OUT_PREFIX [HF_TOKENIZER]
# EVAL_PY is the python of the evaluation venv (lm_eval lives there, not in the training venv); EVAL_GPU picks the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
KIND=$1; MODEL=$2; OUT=$3; HF_TOK=${4:-}
PY=${EVAL_PY:-/root/autodl-tmp/envs/lm05b_eval/bin/python}
DATA=${EVAL_DATA:-configs/data/stage1_mix.yaml}
export CUDA_VISIBLE_DEVICES=${EVAL_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/hf_home}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}   # through hf-mirror, xet downloads of the task datasets stalled; plain HTTP works
# local parquet copies (python -m lm05b.eval.task_data) stand in for datasets whose Hub listings are rate-limited (MMLU)
TASK_DATA=${LM05B_TASK_DATA:-/root/autodl-tmp/eval_data}
[ -d "$TASK_DATA" ] && export LM05B_TASK_DATA=$TASK_DATA
# EVAL_OFFLINE=1 once every task's dataset is cached: no Hub calls at all (the mirror's API quota is shared)
if [ "${EVAL_OFFLINE:-0}" = 1 ]; then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; fi
mkdir -p "$(dirname "$OUT")"
if [ "$KIND" = ckpt ]; then
  SPEC=(--ckpt "$MODEL"); LMSPEC=(--ckpt "$MODEL" --tokenizer "${EVAL_TOKENIZER:-/root/autodl-tmp/tokenizer}")
else
  SPEC=(--hf "$MODEL" ${HF_TOK:+--hf_tokenizer "$HF_TOK"}); LMSPEC=("${SPEC[@]}")
fi
# a Hugging Face model runs in the dtype it was saved in (EVAL_DTYPE=auto): Pythia in fp16, as it was trained;
# lm05b checkpoints always run in bf16, as they are trained
DT=(); [ "$KIND" = hf ] && DT=(--dtype "${EVAL_DTYPE:-auto}")
rc=0
"$PY" -m lm05b.eval.bpb_text "${SPEC[@]}" ${DT[@]+"${DT[@]}"} --data "$DATA" --max_bytes "${EVAL_MAX_BYTES:-4e6}" --ctx 2048 \
  --max_doc_bytes "${EVAL_MAX_DOC_BYTES:-32768}" \
  --out "${OUT}_bpb_text.json" || rc=1
"$PY" -m lm05b.eval.lm_eval_wrapper "${LMSPEC[@]}" ${DT[@]+"${DT[@]}"} --batch_size "${EVAL_BATCH:-16}" \
  ${EVAL_TASKS:+--tasks "$EVAL_TASKS"} ${EVAL_LIMIT:+--limit "$EVAL_LIMIT"} --out "${OUT}_cloze.json" || rc=1
exit $rc
