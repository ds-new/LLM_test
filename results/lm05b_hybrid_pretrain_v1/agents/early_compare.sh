#!/usr/bin/env bash
# Suggestion 3 of the G1 report (user 2026-12-26 06:26: "按照建议进行"): early same-token comparisons with
# Pythia-410M while stage 1 trains. Pythia keeps checkpoints every 1000 steps of 2,097,152 tokens, so the exact
# token matches are lm05b step 4000 = Pythia step2000 (4.19B tokens) and lm05b step 6000 = Pythia step3000
# (6.29B tokens). Each pair is scored with lm05b.eval.bpb_text on GPU 1 right after lm05b's checkpoint appears:
# the documents of the same-compute bar (4 MB per domain, 32 KB per document, ctx 2048), batch 2 to stay within
# the ~14 GB that training leaves free. Text BPB only; the cloze suite waits for the end of stage 1.
#   nohup setsid bash lm05b_agents/early_compare.sh > /root/autodl-tmp/logs/early_compare.log 2>&1 &
set -uo pipefail
cd /root/autodl-tmp/lm05b
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
OUT=/root/autodl-tmp/eval/early; mkdir -p "$OUT"
echo "[early] download start $(date '+%F %T')"
python3 /root/autodl-tmp/lm05b_agents/download_pythia.py step2000 step3000 || { echo "[early] download failed"; exit 1; }
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
COMMON=(--data configs/data/stage1_mix.yaml --max_bytes 4e6 --ctx 2048 --max_doc_bytes 32768 --batch 2)
for pair in 4000:step2000 6000:step3000; do
  s=${pair%%:*}; rev=${pair##*:}
  CK=$(printf '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d' "$s")
  echo "[early] waiting for $CK/DONE"
  while [ ! -f "$CK/DONE" ]; do sleep 120; done
  sleep 60   # let the training loop leave the checkpoint and eval of this step
  echo "[early] lm05b step$s start $(date '+%F %T')"
  nice -n 5 "$PY" -m lm05b.eval.bpb_text --ckpt "$CK" "${COMMON[@]}" --out "$OUT/lm05b_step${s}_bpb_text.json"
  echo "[early] lm05b step$s rc=$? $(date '+%F %T')"
  nice -n 5 "$PY" -m lm05b.eval.bpb_text --hf /root/autodl-tmp/models/pythia-410m/$rev \
    --hf_tokenizer /root/autodl-tmp/models/pythia-410m/main --dtype auto "${COMMON[@]}" \
    --out "$OUT/pythia-410m_${rev}_bpb_text.json"
  echo "[early] pythia $rev rc=$? $(date '+%F %T')"
done
