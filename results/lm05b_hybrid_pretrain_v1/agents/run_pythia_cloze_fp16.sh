#!/usr/bin/env bash
# Patch 19 (2026-12-25 21:25): the cloze path autocast Hugging Face models to bf16 even when they were loaded in fp16,
# so the 20:12 Pythia cloze run was in effect bf16. Check first: LAMBADA on step143000 (lm-eval CLI in fp16: 0.5170).
# If it reaches 0.50, re-score the nine non-MMLU cloze tasks on step14000 / step19000 / step143000 in fp16 on GPU 0.
# MMLU continuation keeps the 20:12 values (near chance; labelled "bf16 autocast" in the tables).
cd /root/autodl-tmp/lm05b
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 LM05B_TASK_DATA=/root/autodl-tmp/eval_data CUDA_VISIBLE_DEVICES=0
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
M=/root/autodl-tmp/models/pythia-410m
O=/root/autodl-tmp/eval/fp16_noamp
mkdir -p "$O"
echo "[fp16] check start $(date '+%F %T')"
nice -n 5 "$PY" -m lm05b.eval.lm_eval_wrapper --hf "$M/step143000" --hf_tokenizer "$M/main" --tasks lambada_openai --out "$O/step143000.lambada_check.json"
acc=$("$PY" -c "import json; print(json.load(open('$O/step143000.lambada_check.json'))['lm_eval']['lambada_openai']['acc,none'])")
echo "[fp16] check lambada acc=$acc $(date '+%F %T')"
"$PY" -c "import sys; sys.exit(0 if float('$acc') >= 0.50 else 1)" || { echo "[fp16] check failed: not re-scoring"; exit 1; }
T=lambada_openai,piqa,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,social_iqa,boolq
for rev in step14000 step19000 step143000; do
  nice -n 5 "$PY" -m lm05b.eval.lm_eval_wrapper --hf "$M/$rev" --hf_tokenizer "$M/main" --tasks "$T" --out "$O/$rev.cloze9.json"
  echo "[fp16] $rev done rc=$? $(date '+%F %T')"
done
echo "[fp16] all done $(date '+%F %T')"
