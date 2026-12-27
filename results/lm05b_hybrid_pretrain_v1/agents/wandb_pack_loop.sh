#!/usr/bin/env bash
# Training agent, 2026-12-25 16:00: api.wandb.ai answers 403 from this instance, so every run logs to wandb offline.
# Every 30 minutes this packs the offline runs into one archive per wandb project (only the latest is kept), for
# wandb sync on the user's Mac (download from JupyterLab: autodl-tmp/wandb_offline/):
#   cd ~/Downloads && tar xzf lm05b-ablations_wandb_latest.tar.gz && wandb sync --project lm05b-ablations wandb/offline-run-*
#   cd ~/Downloads && tar xzf lm05b_wandb_latest.tar.gz && wandb sync --project lm05b wandb/offline-run-*
set -uo pipefail
R=/root/autodl-tmp/runs; O=/root/autodl-tmp/wandb_offline; mkdir -p "$O"
pack() {  # project, then the run-folder patterns whose offline runs belong to it
  local proj=$1; shift
  local st n=0 d p; st=$(mktemp -d); mkdir -p "$st/wandb"
  for p in "$@"; do
    for d in $R/$p/wandb/offline-run-*; do [ -d "$d" ] || continue; cp -r "$d" "$st/wandb/"; n=$((n + 1)); done
  done
  if [ "$n" -gt 0 ]; then
    tar czf "$O/.$proj.tmp.tar.gz" -C "$st" wandb && mv "$O/.$proj.tmp.tar.gz" "$O/${proj}_wandb_latest.tar.gz" \
      && echo "$(date '+%F %T') $proj: $n runs, $(du -h "$O/${proj}_wandb_latest.tar.gz" | cut -f1)"
  fi
  rm -rf "$st"
}
while :; do
  pack lm05b-ablations 'tiny_*' 'proxy_*'
  pack lm05b 'a800x2_*' 'main_*'
  sleep ${PACK_EVERY:-1800}
done
