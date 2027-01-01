#!/usr/bin/env bash
# pack_records_0101.sh - pack the records that exist only on the instance into two archives on the data disk,
# before the 2027-01-01 shutdown (the user accepted collecting them at 15:53). They cannot reach the container in
# bulk (the browser console carries 50,000 characters per call), so they stay on the data disk, which a shutdown
# keeps, for the user to download from JupyterLab. Reads only; writes nothing outside /root/autodl-tmp/records_0101,
# and refuses if that folder exists or less than 3 GiB are free.
#   records_0101/lm05b_records_0101.tar.gz: lm05b_agents/ (all agent records; left out: ms_upload_1605.log, which
#       holds API addresses, the verification copy abl_0101/tree_mod/ and __pycache__), logs/,
#       runs/*/{metrics.jsonl,config.json,DONE,wandb_run_id.txt} (no checkpoints, no wandb folders), eval/ without
#       the lm-eval per-item samples, and wandb_offline/*.tar.gz
#   records_0101/lm05b_eval_samples_0101.tar.gz: eval/**/samples_* (the lm-eval per-item outputs)
#   records_0101/files_records.txt, files_samples.txt: the file lists; MANIFEST.txt: files and bytes per top folder;
#   SHA256SUMS: the two archives; scan.txt: the record files that contain a token-like string (ghp_, hf_ followed by
#   30 or more characters, sk- followed by 20 or more, _xsrf=, a ?token= or &token= of 20 or more hex digits), by name
#   only, never the matches; they are left out. v2 (17:00, before any use): the token pattern and tab-separated stat
#   output for the manifest (paths with spaces), after the red-team re-check.
#   cd /root/autodl-tmp/lm05b_agents/abl_0101 && nice -n 19 ionice -c3 bash pack_records_0101.sh > records/pack_records_0101.log 2>&1
set -euo pipefail
R=/root/autodl-tmp
OUT=$R/records_0101
if [ -e "$OUT" ]; then echo "refused: $OUT exists"; exit 2; fi
free=$(df -B1 --output=avail "$R" | tail -1 | tr -d ' ')
if [ "$free" -lt $((3 * 1024 * 1024 * 1024)) ]; then echo "refused: $free B free, less than 3 GiB"; exit 2; fi
mkdir -p "$OUT"
cd "$R"
{
  find lm05b_agents -type f ! -name 'ms_upload_1605.log' ! -path '*/__pycache__/*' ! -path 'lm05b_agents/abl_0101/tree_mod/*'
  find logs -type f
  find runs -mindepth 2 -maxdepth 2 -type f \( -name metrics.jsonl -o -name config.json -o -name DONE -o -name wandb_run_id.txt \)
  find eval -type f ! -name 'samples_*'
  find wandb_offline -maxdepth 1 -type f -name '*.tar.gz'
} | LC_ALL=C sort > "$OUT/files_records.txt"
find eval -type f -name 'samples_*' | LC_ALL=C sort > "$OUT/files_samples.txt"
# files with a token-like string stay out of the archive; only their names are written (scan.txt)
tr '\n' '\0' < "$OUT/files_records.txt" | xargs -0 grep -lEI 'ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|_xsrf=|[?&]token=[0-9a-f]{20,}' 2> /dev/null | LC_ALL=C sort > "$OUT/scan.txt" || true
if [ -s "$OUT/scan.txt" ]; then
  LC_ALL=C comm -23 "$OUT/files_records.txt" "$OUT/scan.txt" > "$OUT/files_records.tmp" && mv "$OUT/files_records.tmp" "$OUT/files_records.txt"
fi
echo "[pack] $(date '+%F %T') $(wc -l < "$OUT/files_records.txt") record files, $(wc -l < "$OUT/files_samples.txt") sample files; $(wc -l < "$OUT/scan.txt") left out by the scan"
tar czf "$OUT/lm05b_records_0101.tar.gz" -T "$OUT/files_records.txt"
tar czf "$OUT/lm05b_eval_samples_0101.tar.gz" -T "$OUT/files_samples.txt"
( cd "$OUT" && sha256sum lm05b_records_0101.tar.gz lm05b_eval_samples_0101.tar.gz > SHA256SUMS )
for L in files_records.txt files_samples.txt; do
  echo "== $L"
  tr '\n' '\0' < "$OUT/$L" | xargs -0 stat -c '%s	%n' | awk -F '\t' '{split($2, p, "/"); k = p[1] "/" p[2]; n[k]++; b[k] += $1} END {for (k in n) printf "%8d files %14d B  %s\n", n[k], b[k], k}' | LC_ALL=C sort -k5
done > "$OUT/MANIFEST.txt"
ls -l "$OUT" | awk 'NR > 1 {print $5, $9}'
cat "$OUT/SHA256SUMS"
