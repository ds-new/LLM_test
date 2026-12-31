#!/usr/bin/env bash
# wandb_pack.sh OUT.tar.gz ROOT [ROOT...] - collect wandb offline-run-* dirs under the ROOTs (deduplicated by run dir name)
# into a staging folder wandb/, write RUNS.txt (which run is which), and tar it. Extract on the Mac and run:
#   wandb sync --project <name> wandb/offline-run-*
set -euo pipefail
OUT=$1; shift; STG=$(mktemp -d /root/autodl-tmp/r2-wandb-pack.XXXXXX); mkdir -p "$STG/wandb"
find "$@" -maxdepth 6 -type d -name 'offline-run-*' 2>/dev/null | sort | while read -r d; do
  b=$(basename "$d"); [[ -e $STG/wandb/$b ]] && continue
  cp -r "$d" "$STG/wandb/$b"
  python3 - "$d" "$b" >> "$STG/RUNS.txt" <<'PY'
import json, os, sys, glob, time
d, b = sys.argv[1:3]; meta = {}
for p in glob.glob(os.path.join(d, 'files', 'wandb-metadata.json')):
    try: meta = json.load(open(p))
    except Exception: pass
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
print('%s\t%d bytes\t%s\tprogram=%s args=%s\tfrom=%s' % (b, size, time.strftime('%F %T', time.localtime(os.path.getmtime(d))),
      os.path.basename(str(meta.get('program', '?'))), ' '.join(map(str, meta.get('args', [])))[:160], d))
PY
done
( cd "$STG" && tar czf "$OUT" RUNS.txt wandb )
echo "packed: $OUT  $(stat -c %s "$OUT") bytes  sha256=$(sha256sum "$OUT" | cut -c1-64)"; cat "$STG/RUNS.txt"; rm -rf "$STG"
