#!/bin/bash
# Relay after stage 1 (decision-sheet item 4, user approval 12-28 08:41): wait until stage 1 ends normally, deploy patch v3.1
# (or v3) and run its CPU tests, run the pre-registered anneal mix A/B (agents/anneal_ab_design_1415.md), pick the mix with
# relay/ab_decide.py, run the full anneal with it, and average its last 4 checkpoints. No AUTO_SHUTDOWN anywhere: the
# machine stays up whatever happens. Any failure stops the relay at that phase and changes nothing else; relay_status.json
# says where it stopped. Export and benchmark evals are not part of it (they wait for the framing decision).
# Staged 12-28 14:15, red-team review before use. Start once, from any shell:
#   cd /root/autodl-tmp/lm05b_agents/relay && setsid nohup bash relay_after_stage1.sh > relay.log 2>&1 < /dev/null &
# Stop it: kill the relay's bash process (a running arm or anneal keeps going and checkpoints as usual).
set -uo pipefail
R=/root/autodl-tmp; A=$R/lm05b_agents/relay; C=$R/lm05b
cd "$A" || exit 1
source ./relay.env
exec 9> "$A/relay.lock"
flock -n 9 || { echo "[relay] another relay holds relay.lock: not starting"; exit 1; }
st() {  # phase, message -> relay_status.json and the log
  python3 -c 'import json, os, sys, time
p = sys.argv[3]; json.dump({"phase": sys.argv[1], "message": sys.argv[2], "time": time.strftime("%F %T")}, open(p + ".tmp", "w"))
os.replace(p + ".tmp", p)' "$1" "$2" "$A/relay_status.json"
  echo "[relay] $(date '+%F %T') $1: $2"
}
fail() { st stopped "$1"; exit 1; }
free_gb() { df -BG --output=avail "$R" | tail -1 | tr -dc 0-9; }
data_of() { case $1 in A) echo configs/data/anneal_mix.yaml;; B) echo configs/data/anneal_ab_B.yaml;; C) echo configs/data/stage1_mix_en55.yaml;; *) echo "";; esac; }
SETS=(z_loss="$ZLOSS")
if [ "$ZLOSS" != "1e-4" ]; then SETS+=(allow_config_change=true); fi
if [ "$QK_GAIN_WD" != "0" ]; then
  [ "$PATCH" = "v31" ] || fail "QK_GAIN_WD needs PATCH=v31"
  SETS+=(optim.qk_gain_wd="$QK_GAIN_WD")
fi
for arm in ${ARMS//,/ }; do [ -n "$(data_of "$arm")" ] || fail "unknown arm $arm"; done
S1=$R/runs/a800x2_s1/ckpt/step_00022889
source "$VENV/bin/activate" || fail "cannot activate $VENV"
st started "patch $PATCH, z_loss $ZLOSS, qk_gain_wd $QK_GAIN_WD, arms $ARMS, python $(command -v python)"

# 1. stage 1 must end by itself and normally
while pgrep -f launch_stage1_v3.sh > /dev/null || pgrep -f "lm05b\.train" > /dev/null; do
  st waiting "stage 1 still running"; sleep 300
done
[ -f "$S1/DONE" ] && [ -f "$S1/KEEP" ] && [ -f "$S1/optim.pt" ] || fail "no complete, KEEP-marked step_00022889 with optim.pt"
grep -q '^\[run\] exit status 0' "$STAGE1_LOG" || fail "the stage-1 launcher log has no '[run] exit status 0'"
python -c 'import torch, sys; sys.exit(0 if torch.cuda.device_count() == 2 else 1)' || fail "2 GPUs not visible"
st stage1_done "step_00022889 complete and KEEP; GPUs free"

# 2. deploy the patch and the two A/B config files, run the CPU tests and the data gate of every arm
for f in configs/data/anneal_ab_B.yaml configs/train/a800x2_anneal_ab.yaml; do
  if [ -f "$C/$f" ] && ! cmp -s "$A/$f" "$C/$f"; then fail "$f already exists in the code with other content"; fi
done
if [ "$PATCH" = "v31" ]; then bash "$R/lm05b_agents/patch_v31/deploy_v31.sh" || fail "deploy_v31.sh refused (nothing changed)"
else bash "$R/lm05b_agents/patch_v3/deploy_v3.sh" || fail "deploy_v3.sh refused (nothing changed)"; fi
TESTS=tests/test_train_e2e.py; [ "$PATCH" = "v31" ] && TESTS="$TESTS tests/test_v31.py"
(cd "$C" && CUDA_VISIBLE_DEVICES= timeout 1800 python -m pytest -q $TESTS) > "$A/relay_pytest.log" 2>&1 || fail "CPU tests failed after the deploy (relay_pytest.log)"
for f in configs/data/anneal_ab_B.yaml configs/train/a800x2_anneal_ab.yaml; do install -m 644 -D "$A/$f" "$C/$f" || fail "cannot install $f"; done
for arm in ${ARMS//,/ }; do  # the full anneal's budget (6B tokens), as launch_stage1.sh's gate did for stage 1
  (cd "$C" && python -m lm05b.tools.check_data --data "$(data_of "$arm")" --train configs/train/a800x2_anneal.yaml --max_epochs 2.5) \
    >> "$A/relay_datagate.log" 2>&1 || fail "data gate failed for arm $arm (relay_datagate.log)"
done
st deployed "patch $PATCH deployed; $TESTS passed; A/B configs installed; data gate passed for $ARMS"

# 3. the A/B arms: 400 steps each from step_00022889, one eval at the end
for arm in ${ARMS//,/ }; do
  DATA=$(data_of "$arm")
  [ "$(free_gb)" -ge "$MIN_FREE_GB" ] || fail "data disk below ${MIN_FREE_GB}G before arm $arm"
  st "ab_$arm" "running ($DATA)"
  (cd "$C" && NGPU=2 MAX_RETRIES=1 bash scripts/run_train.sh configs/model/main_hybrid_acap.yaml \
     configs/train/a800x2_anneal_ab.yaml "$DATA" --set run_name=a800x2_ab_$arm "${SETS[@]}") > "$A/ab_$arm.log" 2>&1
  grep -q '^\[run\] exit status 0' "$A/ab_$arm.log" || fail "arm $arm did not finish (ab_$arm.log)"
  rm -f "$R/runs/a800x2_ab_$arm"/ckpt/step_*/optim.pt
  if [ -f "$A/eval_dedup_en.py" ]; then
    (cd "$C" && python "$A/eval_dedup_en.py" "$R/runs/a800x2_ab_$arm/ckpt/step_00023289") > "$A/ab_${arm}_dedup.json.tmp" 2> "$A/ab_${arm}_dedup.log" \
      && mv "$A/ab_${arm}_dedup.json.tmp" "$A/ab_${arm}_dedup.json" \
      || st "ab_$arm" "English dedup-subset score failed (ab_${arm}_dedup.log): the decision uses val/en_web/bpb"
  fi
done

# 4. the pre-registered decision
python3 "$A/ab_decide.py" "$ARMS" > "$A/ab_decide.log" 2>&1 || fail "ab_decide.py failed (ab_decide.log)"
CH=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["choice"])' "$A/ab_decision.json")
DATA=$(data_of "$CH"); [ -n "$DATA" ] || fail "decision gave an unknown arm '$CH'"
st decided "arm $CH ($DATA); see ab_decision.json"

# 5. the full anneal: 5,723 steps from step_00022889 with the chosen mix
[ "$(free_gb)" -ge "$MIN_FREE_GB" ] || fail "data disk below ${MIN_FREE_GB}G before the anneal"
st anneal "running ($DATA)"
(cd "$C" && NGPU=2 bash scripts/run_train.sh configs/model/main_hybrid_acap.yaml configs/train/a800x2_anneal.yaml "$DATA" \
   --set "${SETS[@]}") > "$A/anneal.log" 2>&1
grep -q '^\[run\] exit status 0' "$A/anneal.log" || fail "the anneal did not finish (anneal.log; run_train.sh retried crashes from the newest checkpoint)"

# 6. average the last 4 checkpoints (tools/avg_ckpt.py, as planned in configs/train/a800x2_anneal.yaml)
(cd "$C" && python -m lm05b.tools.avg_ckpt --run "$R/runs/a800x2_anneal" --last 4 --out "$R/runs/a800x2_anneal/avg_last4") > "$A/avg.log" 2>&1 \
  || fail "averaging failed (avg.log)"
st done "anneal finished; average of the last 4 checkpoints in runs/a800x2_anneal/avg_last4; export and evals wait for their own checks"
