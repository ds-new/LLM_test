#!/usr/bin/env bash
# Train the 64K tokenizer on a small raw sample, then stream every source into uint16 shards with a bounded disk
# footprint: download a batch of files -> tokenize -> delete the raw files -> stop at the source's token target.
#   PRESET=abl    bash scripts/prepare_data.sh   # pass 1: ~1.9B tokens, then freezes meta_abl.json (ablation data)
#   PRESET=lean60 bash scripts/prepare_data.sh   # 15B tokens, ~30 GB of shards: 2 x A800, 30B-token run
#   PRESET=full   bash scripts/prepare_data.sh   # 58.5B tokens, ~117 GB of shards: the 50B-token 8-GPU plan
# Rerunning resumes every source where it stopped (progress.json in each output directory); a higher target
# continues the same source, so PRESET=abl followed by PRESET=lean60 downloads nothing twice. Override single
# targets with env vars, e.g. EN=6e9 ZH=3.5e9; FINEPHRASE=1e9 adds the optional FinePhrase source.
# Data comes from ModelScope (DATA_HUB=modelscope, the default), except the web code corpus, which only
# Hugging Face serves (through HF_ENDPOINT, hf-mirror by default). Two lanes run side by side so one lane's
# download overlaps the other's tokenization. A lane that failed can be rerun alone (LANES=a or LANES=b); only a
# full pass (LANES=ab) freezes meta_abl.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/hf_home}   # keep hub caches off the 30 GB system disk
DATA_HUB=${DATA_HUB:-modelscope}
ROOT=${ROOT:-/root/autodl-tmp}
RAW=${RAW:-$ROOT/raw}
TOK=${TOK:-$ROOT/tokenizer}
OUT=${OUT:-$ROOT/data/tok}
cpu_quota() {   # cores the container may use: the cgroup CPU quota (nproc follows OMP_NUM_THREADS, 8 on AutoDL images)
  local q="" p=""
  if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); fi
  if [ -n "$q" ] && [ "$q" != max ] && [ "$q" -gt 0 ] 2>/dev/null; then echo $(( q / p )); else OMP_NUM_THREADS= nproc; fi
}
NCPU=${NCPU:-$(cpu_quota)}
LANE_CPU=$(( NCPU > 8 ? (NCPU - 6) / 2 : 1 ))             # cores per lane (two lanes; 6 cores left for training)
W=${WORKERS:-$(( LANE_CPU >= 4 ? 4 : LANE_CPU ))}         # tokenizer workers per lane (a batch holds 2-30 files)
T=${TOK_THREADS:-$(( LANE_CPU / W > 1 ? LANE_CPU / W : 1 ))}   # threads per worker: one big file is one job
BATCH=${BATCH_BYTES:-5e9}                                # raw bytes per batch and lane (two lanes in flight)

# token targets per output directory (stage-1 sources are drawn about twice in the 30B lean60 run)
case "${PRESET:-lean60}" in
  abl)    : "${EN:=0.6e9}" "${EN_HQ:=0.12e9}" "${ZH:=0.45e9}" "${ZH_HQ:=0.1e9}" "${CODE:=0.25e9}" "${CODE_HQ:=0.08e9}" \
              "${MATH:=0.2e9}" "${MATH_HQ:=0.04e9}" "${WIKI:=0.15e9}" ;;
  lean60) : "${EN:=5.0e9}" "${EN_HQ:=0.9e9}" "${ZH:=3.0e9}" "${ZH_HQ:=1.0e9}" "${CODE:=1.8e9}" "${CODE_HQ:=0.6e9}" \
              "${MATH:=1.2e9}" "${MATH_HQ:=0.5e9}" "${WIKI:=1.0e9}" ;;
  full)   : "${EN:=20e9}" "${EN_HQ:=3.6e9}" "${ZH:=12e9}" "${ZH_HQ:=2.6e9}" "${CODE:=7.2e9}" "${CODE_HQ:=2.4e9}" \
              "${MATH:=4.8e9}" "${MATH_HQ:=1.9e9}" "${WIKI:=4.0e9}" ;;
  *) echo "unknown PRESET=${PRESET} (abl | lean60 | full)"; exit 1 ;;
esac

FW=HuggingFaceFW/fineweb-edu;            FW_P=sample/100BT
ZH_R=opencsg/Fineweb-Edu-Chinese-V2.1     # folders 2_3, 3_4, 4_5 by educational score
CODE_R=OpenCoder-LLM/opc-fineweb-code-corpus   # not on ModelScope: always through HF_ENDPOINT
if [ "$DATA_HUB" = modelscope ]; then ANN_R=AI-ModelScope/opc-annealing-corpus; else ANN_R=OpenCoder-LLM/opc-annealing-corpus; fi
FM=HuggingFaceTB/finemath
WK=wikimedia/wikipedia
fetch() {   # a source that still fails after the per-request retries is run again; a rerun resumes where it stopped
  local i
  for i in 1 2 3; do
    python -m lm05b.data.fetch "$@" && return 0
    echo "[prepare] attempt $i of 3 failed: fetch $*"
    if [ "$i" -lt 3 ]; then sleep 120; fi
  done
  return 1
}
H=(--hub "$DATA_HUB")
HF=(--hub hf)

# ---- 1. tokenizer on a raw sample (~7.5 GB, reused and then deleted by step 2)
if [ ! -f "$TOK/tokenizer.json" ]; then
  fetch download "${H[@]}"  --repo $FW     --path $FW_P           --max_bytes 2.2e9  --raw "$RAW"
  fetch download "${H[@]}"  --repo $ZH_R   --path 3_4             --max_bytes 3.0e9  --raw "$RAW"
  fetch download "${HF[@]}" --repo $CODE_R --path data            --max_bytes 0.9e9  --raw "$RAW"
  fetch download "${H[@]}"  --repo $FM     --path finemath-3plus  --max_bytes 0.55e9 --raw "$RAW"
  fetch download "${H[@]}"  --repo $WK     --path 20231101.zh     --max_bytes 0.9e9  --raw "$RAW"
  # the BPE trainer parallelises counting and merging with rayon only when TOKENIZERS_PARALLELISM is not false
  TOKENIZERS_PARALLELISM=true python -m lm05b.data.train_tokenizer \
    --source "$RAW/HuggingFaceFW__fineweb-edu/$FW_P/*.parquet" 0.40 \
    --source "$RAW/opencsg__Fineweb-Edu-Chinese-V2.1/3_4/*.parquet" 0.30 \
    --source "$RAW/OpenCoder-LLM__opc-fineweb-code-corpus/data/*.parquet" 0.12 \
    --source "$RAW/HuggingFaceTB__finemath/finemath-3plus/*.parquet" 0.10 \
    --source "$RAW/wikimedia__wikipedia/20231101.zh/*.parquet" 0.08 \
    --sample_chars "${SAMPLE_CHARS:-6e9}" --vocab_size 65536 --out "$TOK"
fi

# ---- 2. stream each source, two lanes in parallel
P=(prepare --tokenizer "$TOK" --raw "$RAW" --workers "$W" --tok_threads "$T" --batch_bytes "$BATCH"
   --parallel_files "${PARALLEL_FILES:-1}")
echo "[prepare] $NCPU cores: $W workers x $T tokenizer threads per lane"
lane_a() {   # English web, math, Wikipedia (ModelScope)
  fetch "${P[@]}" "${H[@]}" --repo $FW --path $FW_P --out "$OUT/fineweb_edu" --target_tokens "$EN" \
    --slice "$OUT/fineweb_edu_score4:int_score:4:$EN_HQ"
  fetch "${P[@]}" "${H[@]}" --repo $FM --path finemath-3plus --out "$OUT/finemath" --target_tokens "$MATH" \
    --slice "$OUT/finemath4:int_score:4:$MATH_HQ"
  fetch "${P[@]}" "${H[@]}" --repo $WK --path 20231101.zh --path 20231101.en --out "$OUT/wiki" --target_tokens "$WIKI"
}
lane_b() {   # Chinese web (ModelScope), web code (HF_ENDPOINT), annealing code (ModelScope)
  fetch "${P[@]}" "${H[@]}" --repo $ZH_R --path 3_4 --out "$OUT/zh_fineweb_edu" --target_tokens "$ZH"
  fetch "${P[@]}" "${H[@]}" --repo $ZH_R --path 4_5 --out "$OUT/zh_fineweb_edu_score4" --target_tokens "$ZH_HQ" --val_docs 0
  # hf-mirror serves an uncached file slowly (0.4 MB/s on 2026-12-25): fetch 3 code files at once
  fetch "${P[@]}" "${HF[@]}" --repo $CODE_R --path data --out "$OUT/code" --target_tokens "$CODE" \
    --parallel_files "${CODE_PARALLEL_FILES:-3}"
  fetch "${P[@]}" "${H[@]}" --repo $ANN_R --path algorithmic_corpus --path synthetic_code_snippet --path synthetic_qa \
    --out "$OUT/code_anneal" --target_tokens "$CODE_HQ" --val_docs 0
  # optional (ablation a14): FinePhrase rephrasings of FineWeb (the source text sits beside them; only the
  # completion is tokenized). Each raw file holds source + rephrasing, so it downloads about twice the bytes it yields.
  if python -c "import sys; sys.exit(0 if float('${FINEPHRASE:-0}') > 0 else 1)"; then
    fetch "${P[@]}" "${H[@]}" --repo HuggingFaceFW/finephrase --path table --path math --path faq --path tutorial \
      --text_field 'rollout_results[0].text' --out "$OUT/finephrase" --target_tokens "${FINEPHRASE:-0}" --val_docs 0
  fi
}
LOG_DIR=${LOG_DIR:-$ROOT/logs}; mkdir -p "$LOG_DIR"
LANES=${LANES:-ab}   # ab = both lanes; a or b reruns one lane alone (no freeze), e.g. after it failed
rc_a=0; rc_b=0
case "$LANES" in
  ab) lane_b > >(tee -a "$LOG_DIR/prepare_lane_b.log") 2>&1 &
      PID_B=$!
      lane_a 2>&1 | tee -a "$LOG_DIR/prepare_lane_a.log" || rc_a=$?
      wait $PID_B || rc_b=$? ;;
  a)  lane_a 2>&1 | tee -a "$LOG_DIR/prepare_lane_a.log" || rc_a=$? ;;
  b)  lane_b 2>&1 | tee -a "$LOG_DIR/prepare_lane_b.log" || rc_b=$? ;;
  *)  echo "unknown LANES=$LANES (ab | a | b)"; exit 1 ;;
esac
if [ "$rc_a" -ne 0 ] || [ "$rc_b" -ne 0 ]; then echo "[prepare] lane failed (a=$rc_a b=$rc_b)"; exit 1; fi

# ---- 3. pass 1 freezes the ablation data: later passes grow meta.json, ablations keep reading meta_abl.json
if [ "${PRESET:-lean60}" = abl ] && [ "$LANES" = ab ]; then
  for d in "$OUT"/*/; do
    [ -f "$d/meta.json" ] && [ ! -f "$d/meta_abl.json" ] && cp "$d/meta.json" "$d/meta_abl.json" && echo "[prepare] froze ${d}meta_abl.json"
  done
fi
echo "[prepare] shards:"; du -sh "$OUT"/* 2>/dev/null || true
df -h "$ROOT" | tail -1
