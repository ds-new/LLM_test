#!/bin/bash
# arl_analysis one-key (cloud side). Produces figs/*.png, tables/*.csv, RESULTS.md from the transfer bundle.
#
# Full procedure once all three groups and the post-hoc evaluation are done (≈10–15 min in total):
#  1. Machine (browser terminal):  bash /root/autodl-tmp/arl/analysis/machine/extract_all.sh
#     poll /root/autodl-tmp/arl/analysis/out/STATUS until "done" (A-only: ~1 s; with post-hoc stats, B=10000: est. 2–5 min).
#  2. Pull: GET /jupyter/api/contents/autodl-tmp/arl/analysis/out/bundle/INDEX.txt and c<i>.b64 (see PULL.md) and write them
#     verbatim to work/analysis/incoming/ (delete old c*.b64 first). ~6,000 chars per chunk; 3 groups + post-hoc ≈ 10–15 chunks.
#  3. Here:  bash work/analysis/run_all.sh      (unpack with per-chunk md5 check -> plots -> report)
# Degradation: groups without steps_<G>.csv are left out of every figure/table; without final_*.csv (no post-hoc evaluation)
# figs 7–9 are skipped and RESULTS.md §4–6 say "尚无"; checkpoint selection is marked 暂定 until all 5 saved steps have val.
set -euo pipefail
H=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$H"
if [ -f incoming/INDEX.txt ]; then
  python3 unpack.py || { echo "bundle check failed: re-copy the chunks listed above"; exit 1; }
else
  echo "no incoming/INDEX.txt: using existing data/ ($(ls data | tr '\n' ' '))"
fi
python3 plots.py
[ -f data/why_groups.csv ] && python3 why_plots.py || echo "why_plots skipped (no data/why_*.csv)"
[ -f data/items_cols.txt ] && python3 why_final.py >/dev/null || echo "why_final skipped (no data/items_cols.txt)"
python3 report.py
echo "== done: $H/RESULTS.md, $H/figs/, $H/tables/"
