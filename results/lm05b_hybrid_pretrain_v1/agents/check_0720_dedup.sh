#!/bin/bash
# 2026-12-31 07:20 check: English dedup-subset score of the anneal's final checkpoint step_00028612 (the criterion model,
# proposal v3 / 14:25 item (4)) and of avg_last4 (descriptive; its meta.json carries 28612's step, so it is named by path
# and read by the JSON's "ckpt" field), with the relay's own score() command (relay_v2/relay_after_stage1_v2.sh lines
# 208-221, the command used for step_00022889 and the three arms; 12-28 08:41 user decision item 5). GPU 0 only, one
# model at a time, about 50 s each. Red team 07:20 phase 2 adopted: rc taken right after the run and success judged as
# the relay does (rc 0 and a non-empty JSON); the relay's own idle check (relay_lib.py busy: no training process, no
# compute app, no GPU above 2048 MiB, nvidia-smi readable) before each score; TMPDIR on the data disk (relay line 243).
# Refuses (exit 2/3, nothing scored) if any of its outputs exists, an input is missing, eval_dedup_en.py or relay_lib.py
# is not the relay's (0b0997c0cbaf23e0, c0e787d8d6bd68e5), python is not the venv's after lm05b_env.sh, or the GPUs are
# not idle. compute-apps readings go to gpu_before_0720.txt, gpu_mid_0720.txt, gpu_end_0720.txt. Writes nothing else.
# Start: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_0720_dedup.sh > dedup_0720.log 2>&1 < /dev/null &)
set -u
R=/root/autodl-tmp; AG=$R/lm05b_agents; AN=$R/runs/a800x2_anneal
SEL=$AG/dedup_en_sel_1820.npz
cd "$AG" || exit 2
for f in dedup_0720_28612.json dedup_0720_28612.log dedup_0720_avg4.json dedup_0720_avg4.log \
         gpu_before_0720.txt gpu_mid_0720.txt gpu_end_0720.txt; do
  [ -e "$AG/$f" ] && { echo "refused: output exists: $f"; exit 2; }
done
for f in "$SEL" "$AN/ckpt/step_00028612/model.pt" "$AN/ckpt/step_00028612/meta.json" "$AN/ckpt/step_00028612/DONE" \
         "$AN/avg_last4/model.pt" "$AN/avg_last4/meta.json" "$AN/avg_last4/DONE"; do
  [ -e "$f" ] || { echo "refused: missing $f"; exit 2; }
done
source "$R/lm05b_env.sh" || { echo "refused: cannot source lm05b_env.sh"; exit 2; }
[ "$(command -v python)" = "$R/envs/lm05b/bin/python" ] || { echo "refused: python is $(command -v python)"; exit 2; }
export TMPDIR=$R/tmp; mkdir -p "$TMPDIR" || { echo "refused: cannot create $TMPDIR"; exit 2; }
[ "$(sha256sum "$AG/eval_dedup_en.py" | cut -c1-16)" = 0b0997c0cbaf23e0 ] || { echo "refused: eval_dedup_en.py hash differs"; exit 2; }
[ "$(sha256sum "$AG/relay_v2/relay_lib.py" | cut -c1-16)" = c0e787d8d6bd68e5 ] || { echo "refused: relay_lib.py hash differs"; exit 2; }
q() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; }
idle() { PYTHONDONTWRITEBYTECODE=1 python3 "$AG/relay_v2/relay_lib.py" busy --brief; }
{ q; date '+%F %T'; } > "$AG/gpu_before_0720.txt" 2>&1
run() {  # name, checkpoint dir: the relay's score() call, refusing instead of waiting when the GPUs are not idle
  local out=$AG/dedup_0720_$1.json rc why b
  b=$(idle) || { echo "$(date '+%F %T') refused $1: GPUs or training not idle: $b"; return 3; }
  echo "$(date '+%F %T') start $1 ($2)"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 45m python "$AG/eval_dedup_en.py" --ckpt "$2" --out "$out" \
    --cache "$SEL" --require-cache > "${out%.json}.log" 2>&1 < /dev/null
  rc=$?
  if [ "$rc" = 0 ] && [ -s "$out" ]; then echo "$(date '+%F %T') end $1 ok"; return 0; fi
  case $rc in 124) why=timeout ;; 3) why="no valid selection cache (--require-cache)" ;; *) why="see $(basename "${out%.json}.log")" ;; esac
  echo "$(date '+%F %T') end $1 FAILED rc=$rc ($why)"
  return 1
}
run 28612 "$AN/ckpt/step_00028612"; r1=$?
{ q; date '+%F %T'; } > "$AG/gpu_mid_0720.txt" 2>&1
if [ "$r1" = 0 ]; then run avg4 "$AN/avg_last4"; r2=$?; else r2=skipped; echo "avg4 not run: 28612 did not finish"; fi
{ q; date '+%F %T'; } > "$AG/gpu_end_0720.txt" 2>&1
echo "$(date '+%F %T') done 28612=$r1 avg4=$r2"
