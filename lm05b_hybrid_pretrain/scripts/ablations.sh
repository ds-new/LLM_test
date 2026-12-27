#!/usr/bin/env bash
# Prioritised ablation queue (plan section 8). Screen on the tiny model (1B tokens, ~1-2 h on one A800), confirm
# the decisions that change the main run on the proxy (3B tokens). Every run logs to wandb project lm05b-ablations.
#   STAGE=tiny scripts/ablations.sh            # run the whole tiny queue on all local GPUs
#   STAGE=tiny MAX_PRIO=P1 scripts/ablations.sh # P0 and P1 only (the 2-GPU plan: P2 runs when there is time)
# 2026-12-25: P0+P1 trimmed from 16 to 10 runs (user asked to trim; 5 + 5 on two GPUs, about 4 h sooner). Moved to P2:
# a2_adamw_lr4e-3 and a2_adamw_lr8e-3 (AdamW keeps the 2e-3 point, the same RMS-matched lr as NorMuon), a3_whole_matrix,
# and the three switches that Qwen3.5 export cannot carry (a4_value_residual, a5_peri_ln, a12_kda), which could not be
# adopted under the export goal anyway.
#   STAGE=proxy ONLY=a1_dense DATA=configs/data/stage1_mix.yaml scripts/ablations.sh
#   python -m lm05b.tools.summarize_runs --prefix tiny_ --last 3 --baseline tiny_a0_base_s1   # compare
# Tiny runs read the frozen ablation data (configs/data/ablation_mix.yaml). A finished run's checkpoints are deleted
# (KEEP_ABL_CKPT=1 keeps them): decisions use metrics.jsonl and wandb, and 22 tiny checkpoints would need ~20 GB.
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE=${STAGE:-tiny}
DATA=${DATA:-configs/data/ablation_mix.yaml}
DATA_FP=${DATA_FP:-configs/data/ablation_mix_finephrase.yaml}
MAX_PRIO=${MAX_PRIO:-P2}
P2_RUNS=" a2_adamw_lr4e-3 a2_adamw_lr8e-3 a3_whole_matrix a4_value_residual a5_peri_ln a6_xsa a7_relu2 a8_zloss \
a9_rope_half a10_wd0.2 a12_kda a13_neg_eig "
if [ "$STAGE" = tiny ]; then MODEL=configs/model/tiny_hybrid.yaml; TRAIN=configs/train/tiny.yaml
else MODEL=configs/model/proxy_hybrid.yaml; TRAIN=configs/train/proxy.yaml; fi
DENSE=${MODEL/hybrid/dense}; [ -f "$DENSE" ] || DENSE=$MODEL

# name | model yaml | train overrides | model overrides | data yaml (default $DATA)
QUEUE=(
  "a0_base_s1|$MODEL|seed=1|"
  "a0_base_s2|$MODEL|seed=2|"
  "a0_lr1e-3|$MODEL|optim.lr=1e-3|"
  "a0_lr4e-3|$MODEL|optim.lr=4e-3|"
  "a1_dense|$DENSE||layer_pattern=A"
  "a2_adamw_lr2e-3|$MODEL|optim.matrix_optimizer=adamw optim.lr=2e-3|"
  "a2_adamw_lr4e-3|$MODEL|optim.matrix_optimizer=adamw optim.lr=4e-3|"
  "a2_adamw_lr8e-3|$MODEL|optim.matrix_optimizer=adamw optim.lr=8e-3|"
  "a3_muon_plain|$MODEL|optim.normuon=false|"
  "a3_no_cwd|$MODEL|optim.cautious_wd=false|"
  "a3_whole_matrix|$MODEL|optim.muon_split=none|"
  "a4_value_residual|$MODEL||value_residual=true"
  "a5_peri_ln|$MODEL||peri_ln=true"
  "a6_xsa|$MODEL||xsa=true"
  "a7_relu2|$MODEL||mlp_type=relu2"
  "a8_zloss|$MODEL|z_loss=1e-5|"
  "a9_rope_half|$MODEL||rope_fraction=0.5"
  "a10_wd0.2|$MODEL|optim.weight_decay=0.2|"
  "a11_d2z|$MODEL|schedule.decay_fraction=1.0 schedule.decay_type=linear|"
  "a12_kda|$MODEL||gdn_decay=channel"
  "a13_neg_eig|$MODEL||gdn_neg_eigval=true"
  "a14_finephrase|$MODEL|||$DATA_FP"
)
# CLAIM=1: several workers share the queue (scripts/ablations_parallel.sh runs one per GPU). A worker takes a run by
# creating runs/.claims/<run> (mkdir is atomic); a claim whose worker is gone is taken over.
CLAIM_DIR=/root/autodl-tmp/runs/.claims
claim() {
  local d="$CLAIM_DIR/$1"
  mkdir -p "$CLAIM_DIR"
  if mkdir "$d" 2>/dev/null; then echo $$ > "$d/pid"; return 0; fi
  local p; p=$(cat "$d/pid" 2>/dev/null)
  if [ -n "$p" ] && [ "$p" != $$ ] && kill -0 "$p" 2>/dev/null; then return 1; fi
  echo $$ > "$d/pid"; return 0
}
for item in "${QUEUE[@]}"; do
  IFS='|' read -r name model tset mset data <<< "$item"
  [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
  if [ -z "${ONLY:-}" ] && [ "$MAX_PRIO" != P2 ] && [[ "$P2_RUNS" == *" $name "* ]]; then echo "=== skip $name (P2)"; continue; fi
  if [ -f "/root/autodl-tmp/runs/${STAGE}_${name}/DONE" ]; then echo "=== $STAGE/$name already done"; continue; fi
  if [ "${CLAIM:-0}" = 1 ] && ! claim "${STAGE}_${name}"; then echo "=== $STAGE/$name taken by another worker"; continue; fi
  echo "=== $STAGE/$name"
  args=(--set "run_name=${STAGE}_${name}")
  [ -n "$tset" ] && args+=($tset)
  [ -n "$mset" ] && args+=(--model_set $mset)
  AUTO_SHUTDOWN=0 bash scripts/run_train.sh "$model" "$TRAIN" "${data:-$DATA}" "${args[@]}"
  rc=$?
  run_dir="/root/autodl-tmp/runs/${STAGE}_${name}"
  if [ "$rc" -eq 0 ]; then
    date +%FT%T > "$run_dir/DONE"
    [ "${KEEP_ABL_CKPT:-0}" = 1 ] || rm -rf "$run_dir/ckpt"
  else
    echo "=== $STAGE/$name exited with $rc"
    [ "${CLAIM:-0}" = 1 ] && rm -rf "$CLAIM_DIR/${STAGE}_${name}"   # free it for a later pass
    [ "$rc" -eq 3 ] && break   # stopped by a signal: leave the queue
  fi
done
