"""metrics.jsonl of one run -> wandb offline run, packed for `wandb sync --project motor-r2-a2 wandb/offline-run-*` on the user's machine. Prints no metric."""
import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): print('already packed', out); return
    os.environ.update(WANDB_MODE='offline', WANDB_SILENT='true'); import wandb
    tmp = out.with_suffix('.dir'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); c = json.loads((Path(a.run) / 'run_config.json').read_text())
    w = wandb.init(project='motor-r2-a2', name=a.name, dir=str(tmp), config={k: c[k] for k in ('version', 'arm', 'seed', 'steps', 'model')}); n = 0
    for line in (Path(a.run) / 'metrics.jsonl').read_text().splitlines(): r = json.loads(line); w.log(r['data'], step=r['step']); n += 1
    w.finish()
    with tarfile.open(f'{out}.tmp', 'w:gz') as t: t.add(tmp / 'wandb', 'wandb')
    os.replace(f'{out}.tmp', out); shutil.rmtree(tmp); print('packed', n, 'steps ->', out, out.stat().st_size, 'bytes')


if __name__ == '__main__': main()
