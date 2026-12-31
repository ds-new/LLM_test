#!/usr/bin/env bash
# abl_1231.sh - the tiny ablations of 2026-12-31 (plan table: value residual, Peri-LN, XSA, ReLU2 FFN, output
# z-loss) with two fresh base seeds as the reference under the current code. Same model, train and data configs as
# the 12-25 tiny queue (scripts/ablations.sh f0f52e9f555dc0ad); run names t1231_<name>; one worker per GPU, each
# running its lines of specs_1231.txt in file order, one run at a time.
#   cd /root/autodl-tmp/lm05b_agents/abl_1231
#   nohup setsid bash abl_1231.sh 0 > records/worker_gpu0.log 2>&1 < /dev/null &
#   (start the GPU 1 worker about 60 s later, as scripts/ablations_parallel.sh staggers its workers)
# Before each run it refuses (exit 2) unless: the run directory does not exist; the GPU has no compute app and at
# most 2048 MiB in use (each reading is saved under records/); no lm-eval, cloze-runner, export or export-verify
# process is running; at least 4 GiB are free on the data disk. A run that fails is logged and the worker goes on
# to its next line; rc 3 (stopped by a signal) or 4 (config refused) stops the worker. On success it writes DONE
# and removes the run's ckpt/ (as scripts/ablations.sh does without KEEP_ABL_CKPT). AUTO_SHUTDOWN is forced to 0.
# ABL_DRY=1 only prints the command line of each run for this GPU (a parse check); it creates records/ and nothing else.
set -uo pipefail
GPU=${1:?usage: abl_1231.sh GPU}
case "$GPU" in 0|1) ;; *) echo "GPU must be 0 or 1"; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
SPECS=$HERE/specs_1231.txt
REC=$HERE/records
mkdir -p "$REC"
REPO=/root/autodl-tmp/lm05b
RUNS=/root/autodl-tmp/runs
MODEL=configs/model/tiny_hybrid.yaml
TRAIN=configs/train/tiny.yaml
DATA=configs/data/ablation_mix.yaml
MIN_FREE=$((4 * 1024 * 1024 * 1024))
ts() { date '+%F %T'; }
echo "[abl] $(ts) worker gpu $GPU start; abl_1231.sh $(sha256sum "$0" | cut -c1-16)" \
     "specs_1231.txt $(sha256sum "$SPECS" | cut -c1-16) run_train.sh $(sha256sum "$REPO/scripts/run_train.sh" | cut -c1-16)"
mapfile -t LINES < "$SPECS"   # read the specs first: nothing in the loop can consume them from stdin
for line in "${LINES[@]}"; do
  case "$line" in ''|'#'*) continue ;; esac
  IFS='|' read -r name gpu tset mset <<< "$line"
  [ "$gpu" = "$GPU" ] || continue
  run=t1231_$name
  dir=$RUNS/$run
  args=(--set "run_name=$run")
  [ -n "$tset" ] && args+=($tset)
  [ -n "$mset" ] && args+=(--model_set $mset)
  if [ "${ABL_DRY:-0}" = 1 ]; then   # parse check only: print the command, touch nothing
    echo "[abl] dry $run: CUDA_VISIBLE_DEVICES=$GPU NGPU=1 AUTO_SHUTDOWN=0 bash scripts/run_train.sh $MODEL $TRAIN $DATA ${args[*]}"
    continue
  fi
  if [ -e "$dir" ]; then echo "[abl] $(ts) refuse $run: $dir exists"; exit 2; fi
  apps=$REC/compute_apps_${run}_$(date +%H%M%S).csv
  nvidia-smi -i "$GPU" --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > "$apps" 2>&1
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  echo "memory.used_mib=${used:-unknown}" >> "$apps"
  if [ "$(grep -c . "$apps")" -ne 2 ] || ! [ "${used:-x}" -le 2048 ] 2>/dev/null; then
    echo "[abl] $(ts) refuse $run: GPU $GPU not idle (see $apps)"; exit 2
  fi
  if pgrep -f 'lm_eva[l]|run_cloze_090[0]|verify_export_090[0]|export_floor_090[0]|eval_mode[l]' > /dev/null; then
    echo "[abl] $(ts) refuse $run: an evaluation or export process is running"; exit 2
  fi
  free=$(df -B1 --output=avail /root/autodl-tmp | tail -1 | tr -d ' ')
  if ! [ "${free:-0}" -ge "$MIN_FREE" ] 2>/dev/null; then
    echo "[abl] $(ts) refuse $run: free ${free:-unknown} B < $MIN_FREE B"; exit 2
  fi
  echo "[abl] $(ts) start $run on GPU $GPU (free $free B): ${args[*]}"
  ( cd "$REPO" && CUDA_VISIBLE_DEVICES=$GPU NGPU=1 AUTO_SHUTDOWN=0 \
      bash scripts/run_train.sh "$MODEL" "$TRAIN" "$DATA" "${args[@]}" ) < /dev/null
  rc=$?
  echo "[abl] $(ts) end $run rc=$rc"
  if [ "$rc" -eq 0 ]; then
    date +%FT%T > "$dir/DONE"
    rm -rf "$dir/ckpt"
  elif [ "$rc" -eq 3 ] || [ "$rc" -eq 4 ]; then
    echo "[abl] $(ts) worker gpu $GPU stops (rc=$rc)"; exit "$rc"
  fi
done
echo "[abl] $(ts) worker gpu $GPU done"
