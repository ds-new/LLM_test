#!/usr/bin/env bash
# abl_moe_0102.sh - the tiny mixture-of-experts comparison of 2027-01-02: moe (8 routed SwiGLU experts of width 512,
# top 2, plus a shared expert of width 512: the base's active MLP width and FLOPs) and dense3 (d_ff 4608: moe's total
# parameters, 1.45x the FLOPs), both at seed 1234, against t0102_base (the same seed, day and code; the MoE option is
# off there and changes nothing when off: verify_off_moe_0102.py). Same wrapper as abl_0102.sh v3 (7f76e751ff1ed9c5)
# with only these changes: specs_moe_0102.txt; the hash of lm05b/model/layers.py (the MoE layer) logged at the start
# as well; a refusal (exit 2) before a run with moe_experts when the installed ModelConfig has no moe_experts; no
# gdn2 import check and no kept checkpoint (every run's ckpt/ is removed after DONE).
#   cd /root/autodl-tmp/lm05b_agents/abl_0102
#   nohup setsid bash abl_moe_0102.sh 0 > records/worker_moe_gpu0.log 2>&1 < /dev/null &
#   (start the GPU 1 worker about 60 s later, as scripts/ablations_parallel.sh staggers its workers)
# Before each run it refuses (exit 2) unless: the run directory does not exist; the GPU has no compute app and at
# most 2048 MiB in use (each reading is saved under records/); no lm-eval, cloze-runner, export or export-verify
# process is running; at least 4 GiB are free on the data disk and 1 GiB on the system disk. A run that fails is logged and the
# worker goes on to its next line; rc 3 (stopped by a signal) or 4 (config refused) stops the worker. On success it
# writes DONE and removes the run's ckpt/ (as scripts/ablations.sh does without KEEP_ABL_CKPT). AUTO_SHUTDOWN is
# forced to 0. ABL_DRY=1 only prints the command line of each run for this GPU (a parse check); it creates records/
# and nothing else.
set -uo pipefail
GPU=${1:?usage: abl_0102.sh GPU}
case "$GPU" in 0|1) ;; *) echo "GPU must be 0 or 1"; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
SPECS=$HERE/specs_moe_0102.txt
REC=$HERE/records
mkdir -p "$REC"
REPO=/root/autodl-tmp/lm05b
RUNS=/root/autodl-tmp/runs
MODEL=configs/model/tiny_hybrid.yaml
TRAIN=configs/train/tiny.yaml
DATA=configs/data/ablation_mix.yaml
MIN_FREE=$((4 * 1024 * 1024 * 1024))
MIN_FREE_ROOT=$((1024 * 1024 * 1024))
ENVSH=/root/autodl-tmp/lm05b_env.sh
# shellcheck disable=SC1090
source "$ENVSH"   # the 12-31 workers ran with it sourced: venv (fla), caches on the data disk
ts() { date '+%F %T'; }
if ! python -c 'import fla' 2> /dev/null; then
  echo "[abl] $(ts) refuse: $(command -v python) cannot import fla"; exit 2
fi
echo "[abl] $(ts) worker gpu $GPU start; abl_moe_0102.sh $(sha256sum "$0" | cut -c1-16) lm05b_env.sh $(sha256sum "$ENVSH" | cut -c1-16)" \
     "specs_moe_0102.txt $(sha256sum "$SPECS" | cut -c1-16) run_train.sh $(sha256sum "$REPO/scripts/run_train.sh" | cut -c1-16)" \
     "config.py $(sha256sum "$REPO/lm05b/config.py" | cut -c1-16) model.py $(sha256sum "$REPO/lm05b/model/model.py" | cut -c1-16)" \
     "gdn.py $(sha256sum "$REPO/lm05b/model/gdn.py" | cut -c1-16) layers.py $(sha256sum "$REPO/lm05b/model/layers.py" | cut -c1-16)" \
     "flops.py $(sha256sum "$REPO/lm05b/tools/flops.py" | cut -c1-16)" \
     "python $(command -v python)" \
     "$(python -c 'import fla, hashlib, os, fla.ops.gdn2 as m; p = os.path.join(os.path.dirname(m.__file__), "chunk.py"); print("fla", fla.__version__, "gdn2/chunk.py", hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])' 2> /dev/null || echo "fla.ops.gdn2 not importable")"
mapfile -t LINES < "$SPECS"   # read the specs first: nothing in the loop can consume them from stdin
for line in "${LINES[@]}"; do
  case "$line" in ''|'#'*) continue ;; esac
  IFS='|' read -r name gpu tset mset <<< "$line"
  [ "$gpu" = "$GPU" ] || continue
  run=t0102_$name
  dir=$RUNS/$run
  args=(--set "run_name=$run")
  [ -n "$tset" ] && args+=($tset)
  [ -n "$mset" ] && args+=(--model_set $mset)
  if [ "${ABL_DRY:-0}" = 1 ]; then   # parse check only: print the command, touch nothing
    echo "[abl] dry $run: CUDA_VISIBLE_DEVICES=$GPU NGPU=1 AUTO_SHUTDOWN=0 bash scripts/run_train.sh $MODEL $TRAIN $DATA ${args[*]}"
    continue
  fi
  if [ -e "$dir" ]; then echo "[abl] $(ts) refuse $run: $dir exists"; exit 2; fi
  case " $mset " in
    *" moe_experts="*)
      if ! ( cd "$REPO" && python -c 'from lm05b.config import ModelConfig; assert hasattr(ModelConfig, "moe_experts")' ) 2> /dev/null; then
        echo "[abl] $(ts) refuse $run: the installed lm05b has no moe_experts option"; exit 2
      fi ;;
  esac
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
  free_root=$(df -B1 --output=avail / | tail -1 | tr -d ' ')
  if ! [ "${free_root:-0}" -ge "$MIN_FREE_ROOT" ] 2>/dev/null; then
    echo "[abl] $(ts) refuse $run: system disk free ${free_root:-unknown} B < $MIN_FREE_ROOT B"; exit 2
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
