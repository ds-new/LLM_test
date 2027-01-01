#!/bin/bash
# Descriptive cloze runs of the 12-31 10:45 plan, items (5) and (11) (desc_queue_1715.sh, 2026-12-31 17:15).
# One lane per GPU, one model after another, only through the registered and reviewed scripts:
#   lane A, GPU 0: our checkpoints 22889, avg_last4 and arm A at 23289:
#     export_floor_0900.py -> verify_export_0900.py (GPU) -> precheck_0900.py -> run_cloze_0900.sh
#   lane B, GPU 1: Pythia-410M step143000, step19000 and step14000 (main/ tokenizer; their pre-checks of 10:35), then
#     DataDecide-530M step32500 and step57776: check_1415_ddconv.py --save -> precheck_0900.py -> run_cloze_0900.sh,
#     then our arms B and A_rep at 23289 as in lane A
#   (v2 17:30 after rt_check_1715: arms B and A_rep moved to lane B to balance the lanes; minors q1-q6 adopted)
# usage (one lane per process, started by hand):
#   cd /root/autodl-tmp/lm05b_agents/cloze_0900 && nohup bash desc_queue_1715.sh A|B [AFTER_PID] \
#       > /root/autodl-tmp/eval/cloze_0900/records/desc_queue_1715_<lane>.log 2>&1 &
#   AFTER_PID: first wait until that process (the robustness chain on the lane's GPU) has ended.
# Rules (decision 10:45 (11) and the standing constraints):
#  - every CPU-heavy step (export, conversion, export check, pre-check) holds one lock (flock), so at most one of them
#    runs at a time beside the contamination scan: two heavy CPU jobs; every CPU step at nice 19;
#  - before an export or a conversion the lane waits until 6 GiB are free (the exporter refuses below 5.5 GiB; polls
#    every 60 s; after 90 min the lane stops), and checks again once it holds the lock; run_cloze_0900.sh keeps its own
#    3 GiB floor;
#  - before each GPU step the GPU's compute-apps list is saved under records/ and must be empty;
#  - a model whose output folder or log already exists (done, or failed earlier: check by hand) is skipped; the old
#    pre-check of a folder made again (lm05b_22889,
#    dd530m_step32500) is renamed to .before_1715, never deleted, and a new pre-check is made;
#  - after a run with rc 0: the folder's records are copied to records/<name>_export_1715/ (or _conv_1715/) and compared
#    with cmp; for an export, the exporter's model_pt_sha256 is checked against the source model.pt; then the folder is
#    deleted, only if it is under /root/autodl-tmp/exports/ and this lane made it in this process; samples files are
#    left as written (gzipped later by hand, after the numbers are extracted); step logs are appended to, never cut;
#  - a failure stops that model and leaves its folder in place; the lane then stops if a folder it made is left behind
#    (so that the disk does not fill), else it goes on to the next model.
# DESC_TEST_ROOT (container test bed only) replaces /root/autodl-tmp; never set on the instance.
# Exit 0 every model of the lane ran (or was skipped as already done); 1 a model failed; 2 refused; 3 GPU busy.
set -u
LANE=${1:-}; AFTER=${2:-}
R=${DESC_TEST_ROOT:-/root/autodl-tmp}; C=$R/lm05b_agents/cloze_0900; O=$R/eval/cloze_0900; E=$R/exports; PYE=$R/envs/lm05b_eval/bin/python
LOCK=$C/.cpu_heavy_1715.lock
NEED=$((6 * 1024 * 1024 * 1024))
case $LANE in A) GPU=0 ;; B) GPU=1 ;; *) echo "usage: bash desc_queue_1715.sh A|B [AFTER_PID]"; exit 2 ;; esac
[ -z "$AFTER" ] || [[ $AFTER =~ ^[0-9]+$ ]] || { echo "refused: AFTER_PID must be a number"; exit 2; }
log() { echo "[desc $LANE] $(date '+%F %T') $*"; }
free_b() { df -B1 --output=avail "$R" | tail -1 | tr -d ' '; }
wait_disk() {
  local t=0
  while [ "$(free_b)" -lt "$NEED" ]; do
    [ $t -ge 90 ] && { log "disk: $(free_b) B free after 90 min of waiting, need $NEED; lane $LANE stops"; exit 1; }
    sleep 60; t=$((t + 1))
  done
  return 0
}
gpu_idle() {  # TAG
  local f=$O/records/compute_apps_desc_${LANE}_$1_$(date +%H%M%S).csv
  nvidia-smi -i $GPU --query-compute-apps=pid,used_memory --format=csv,noheader > "$f" 2>&1 || { log "nvidia-smi failed"; return 1; }
  if [ -s "$f" ]; then log "GPU $GPU busy before $1: $(tr '\n' ' ' < "$f")"; return 1; fi
  return 0
}
heavy() { flock "$LOCK" nice -n 19 "$@"; }
# heavy_disk: as heavy, and once the lock is held, refuse (exit 4) unless NEED bytes are free
heavy_disk() {
  flock "$LOCK" bash -c 'f=$(df -B1 --output=avail "$1" | tail -1 | tr -d " "); [ "$f" -ge "$2" ] || { echo "disk: $f B free under the lock, need $2"; exit 4; }; shift 2; exec nice -n 19 "$@"' _ "$R" "$NEED" "$@"
}
LEFT=  # a folder this lane made and could not delete
new_precheck() {  # NAME FOLDER [TOKENIZER]
  local key p
  key=$(echo "$2" | tr '/' '_'); p=$O/records/precheck_$key.json
  if [ -e "$p" ]; then
    mv -n "$p" "$p.before_1715" && [ ! -e "$p" ] || { log "$1: could not move the old pre-check $p"; return 1; }
    log "$1: old pre-check renamed to $(basename "$p").before_1715"
  fi
  (cd "$C" && heavy bash env_0900.sh cpu "$PYE" -I precheck_0900.py "$2" ${3:+"$3"}) >> "$O/records/precheck_${1}_1715.log" 2>&1
  local rc=$?; [ $rc = 0 ] || { log "$1: pre-check rc=$rc"; return 1; }
  return 0
}
run_one() {  # NAME FOLDER [TOKENIZER]
  gpu_idle "run_$1" || exit 3
  log "$1: run start"
  (cd "$C" && RC_TOKENIZER=${3:-} bash run_cloze_0900.sh $GPU "$1" "$2") >> "$O/records/launch_$1.log" 2>&1
  local rc=$?; log "$1: run rc=$rc"; [ $rc = 0 ] || return 1
  return 0
}
drop_folder() {  # NAME FOLDER RECORDS_DIR FILE...
  local n=$1 x=$2 d=$3 f; shift 3
  case "$x" in "$E"/lm05b_*|"$E"/dd530m_*) ;; *) log "$n: refusing to delete $x"; return 1 ;; esac
  [ -e "$d" ] && { log "$n: $d exists"; return 1; }
  mkdir -p "$d" || return 1
  for f in "$@"; do
    cp -n "$x/$f" "$d/$f" && cmp -s "$x/$f" "$d/$f" || { log "$n: record $f not copied, $x kept"; return 1; }
  done
  rm -rf -- "$x" && log "$n: $x deleted, records in $(basename "$d")/"
}
lm05b_model() {  # NAME CKPT EXPORT
  local n=$1 ck=$2 x=$3 rc
  if [ -e "$O/$n" ] || [ -e "$O/$n.log" ]; then log "$n: output or log exists (done, or failed earlier: check by hand), skipped"; return 0; fi
  [ -f "$ck/model.pt" ] || { log "$n: no $ck/model.pt"; return 1; }
  [ -e "$x" ] && { log "$n: $x exists (not made by this lane)"; return 1; }
  wait_disk
  log "$n: export start"
  (cd "$R/lm05b" && source "$R/lm05b_env.sh" && CUDA_VISIBLE_DEVICES= heavy_disk "$PYE" "$C/export_floor_0900.py" \
      --ckpt "$ck" --out "$x") >> "$O/records/${n}_export_1715.log" 2>&1
  rc=$?; [ -d "$x" ] && LEFT=$x
  [ $rc = 0 ] || { log "$n: export rc=$rc"; return 1; }
  gpu_idle "verify_$n" || exit 3
  log "$n: export check start"
  (cd "$C" && heavy bash env_0900.sh $GPU "$PYE" -I verify_export_0900.py --ckpt "$ck" --export "$x" \
      --out "$x/verify_0900.json") >> "$O/records/${n}_verify_1715.log" 2>&1
  rc=$?; [ $rc = 0 ] || { log "$n: export check rc=$rc"; return 1; }
  new_precheck "$n" "$x" || return 1
  run_one "$n" "$x" || return 1
  local want got
  want=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_pt_sha256"])' "$x/lm05b_export.json") || return 1
  got=$(heavy sha256sum "$ck/model.pt" | cut -d' ' -f1)
  [ "$want" = "$got" ] || { log "$n: model.pt sha256 $got differs from the export record $want; $x kept"; return 1; }
  drop_folder "$n" "$x" "$O/records/${n}_export_1715" lm05b_export.json verify_0900.json config.json || return 1
  LEFT=
}
dd_model() {  # NAME SOURCE CONVERSION
  local n=$1 src=$2 x=$3 rc
  if [ -e "$O/$n" ] || [ -e "$O/$n.log" ]; then log "$n: output or log exists (done, or failed earlier: check by hand), skipped"; return 0; fi
  [ -f "$src/config.json" ] || { log "$n: no $src/config.json"; return 1; }
  [ -e "$x" ] && { log "$n: $x exists (not made by this lane)"; return 1; }
  wait_disk
  log "$n: conversion start"
  (cd "$R/lm05b_agents" && CUDA_VISIBLE_DEVICES= heavy_disk "$PYE" check_1415_ddconv.py "$src" --save "$x") \
      >> "$O/records/${n}_conv_1715.log" 2>&1
  rc=$?; [ -d "$x" ] && LEFT=$x
  [ $rc = 0 ] || { log "$n: conversion rc=$rc"; return 1; }
  new_precheck "$n" "$x" || return 1
  run_one "$n" "$x" || return 1
  (cd "$src" && find . -type f -print0 | sort -z | heavy xargs -0 sha256sum) > "$O/records/${n}_source_sha256_1715.txt" \
      || { log "$n: source hashes failed; $x kept"; return 1; }
  local extra=; [ -f "$x/SOURCE.json" ] && extra=SOURCE.json
  drop_folder "$n" "$x" "$O/records/${n}_conv_1715" config.json generation_config.json $extra || return 1
  LEFT=
}
pythia_model() {  # NAME FOLDER
  local n=$1
  if [ -e "$O/$n" ] || [ -e "$O/$n.log" ]; then log "$n: output or log exists (done, or failed earlier: check by hand), skipped"; return 0; fi
  run_one "$n" "$2" "$R/models/pythia-410m/main" || return 1
}
if [ -n "$AFTER" ]; then
  log "waiting for PID $AFTER"
  while kill -0 "$AFTER" 2>/dev/null; do sleep 30; done
fi
log "lane $LANE on GPU $GPU starts; $(free_b) B free"
fail=0
step() {  # FUNCTION ARGS...
  "$@" && return 0
  fail=1
  if [ -n "$LEFT" ]; then log "stop: $LEFT is left behind"; log "lane $LANE ends rc=1"; exit 1; fi
}
if [ "$LANE" = A ]; then
  step lm05b_model e22889 "$R/runs/a800x2_s1/ckpt/step_00022889" "$E/lm05b_22889"
  step lm05b_model eavg4 "$R/runs/a800x2_anneal/avg_last4" "$E/lm05b_avg_last4"
  step lm05b_model eA23289 "$R/runs/a800x2_ab_A/ckpt/step_00023289" "$E/lm05b_ab_A_23289"
else
  step pythia_model pythia410m_step143000 "$R/models/pythia-410m/step143000"
  step pythia_model pythia410m_step19000 "$R/models/pythia-410m/step19000"
  step pythia_model pythia410m_step14000 "$R/models/pythia-410m/step14000"
  step dd_model dd530m_step32500 "$R/models/refs/datadecide-fwedu-530m_step32500" "$E/dd530m_step32500"
  step dd_model dd530m_step57776 "$R/models/refs/datadecide-fwedu-530m_step57776" "$E/dd530m_step57776"
  step lm05b_model eB23289 "$R/runs/a800x2_ab_B/ckpt/step_00023289" "$E/lm05b_ab_B_23289"
  step lm05b_model eArep23289 "$R/runs/a800x2_ab_A_rep/ckpt/step_00023289" "$E/lm05b_ab_A_rep_23289"
fi
log "lane $LANE ends rc=$fail; $(free_b) B free"
exit $fail
