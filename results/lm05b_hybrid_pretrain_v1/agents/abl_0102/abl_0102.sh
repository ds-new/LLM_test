#!/usr/bin/env bash
# abl_0102.sh - the tiny linear-attention ablations of 2027-01-02: gdn2 (Gated DeltaNet-2: channel-wise decay plus
# channel-wise erase and write gates), gdn_wide (the base GDN with d_ff 2144, the same parameters and FLOPs as gdn2),
# kda (channel-wise decay only) and base (the unchanged tiny model at seed 1234: the same-seed, same-day control).
# The G1 reference is the two 12-31 base seeds (t1231_a0_base_s1/s2), trained with the same model, train and data
# configs; the new gdn_gates option is off there and in kda, gdn_wide and base, and changes nothing when off
# (verify_off_0102.py: the default and KDA tiny models are bit-identical to the old code's).
# Same wrapper as abl_0101.sh v3 (6762926e8c2b9dfc) with only these changes: specs_0102.txt, run names t0102_<name>,
# the hash of lm05b/model/gdn.py, fla's version and the hash of fla/ops/gdn2/chunk.py logged at the start as well
# (v2, after rt_check_0102 m4 and m6), a refusal (exit 2) before a run with gdn_gates=channel when fla.ops.gdn2 cannot
# be imported, no loop-gate copy (no run here has a loop), and (v3, after rt_check_0102_recheck N1) the final
# checkpoint of gdn2 and kda kept instead of removed, so that the recurrent state's norm can be probed later at long
# contexts without retraining (Zhang et al. 2026, KDA+, report GDN-2 state growth in long-context training).
#   cd /root/autodl-tmp/lm05b_agents/abl_0102
#   nohup setsid bash abl_0102.sh 0 > records/worker_gpu0.log 2>&1 < /dev/null &
#   (start the GPU 1 worker about 60 s later, as scripts/ablations_parallel.sh staggers its workers)
# Before each run it refuses (exit 2) unless: the run directory does not exist; the GPU has no compute app and at
# most 2048 MiB in use (each reading is saved under records/); no lm-eval, cloze-runner, export or export-verify
# process is running; at least 4 GiB are free on the data disk and 1 GiB on the system disk. A run that fails is logged and the
# worker goes on to its next line; rc 3 (stopped by a signal) or 4 (config refused) stops the worker. On success it
# writes DONE and removes the run's ckpt/ (as scripts/ablations.sh does without KEEP_ABL_CKPT), except for gdn2 and
# kda, whose last checkpoint (keep_last_ckpts 1) stays. AUTO_SHUTDOWN is
# forced to 0. ABL_DRY=1 only prints the command line of each run for this GPU (a parse check); it creates records/
# and nothing else.
set -uo pipefail
GPU=${1:?usage: abl_0102.sh GPU}
case "$GPU" in 0|1) ;; *) echo "GPU must be 0 or 1"; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
SPECS=$HERE/specs_0102.txt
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
echo "[abl] $(ts) worker gpu $GPU start; abl_0102.sh $(sha256sum "$0" | cut -c1-16) lm05b_env.sh $(sha256sum "$ENVSH" | cut -c1-16)" \
     "specs_0102.txt $(sha256sum "$SPECS" | cut -c1-16) run_train.sh $(sha256sum "$REPO/scripts/run_train.sh" | cut -c1-16)" \
     "config.py $(sha256sum "$REPO/lm05b/config.py" | cut -c1-16) model.py $(sha256sum "$REPO/lm05b/model/model.py" | cut -c1-16)" \
     "gdn.py $(sha256sum "$REPO/lm05b/model/gdn.py" | cut -c1-16) flops.py $(sha256sum "$REPO/lm05b/tools/flops.py" | cut -c1-16)" \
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
    *" gdn_gates=channel "*)
      if ! python -c 'import fla.ops.gdn2' 2> /dev/null; then
        echo "[abl] $(ts) refuse $run: $(command -v python) cannot import fla.ops.gdn2"; exit 2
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
    case "$name" in
      gdn2|kda) echo "[abl] $(ts) keep $dir/ckpt (final checkpoint, for a state-norm probe)" ;;
      *) rm -rf "$dir/ckpt" ;;
    esac
  elif [ "$rc" -eq 3 ] || [ "$rc" -eq 4 ]; then
    echo "[abl] $(ts) worker gpu $GPU stops (rc=$rc)"; exit "$rc"
  fi
done
echo "[abl] $(ts) worker gpu $GPU done"
