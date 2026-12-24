"""Training parquet for verl: 280 tasks from each of the 35 training families (9,800 prompts), half in each prompt variant. The training seed decides
which come first. A task that already occurs in training or in an evaluation set is skipped for the next index of the same variant."""
import argparse
import hashlib
import json
from pathlib import Path

from . import tasks
from .families import GROUPS
from .settings import AUDIT_PER_FAMILY, DEV_PER_FAMILY, TEST_PER_FAMILY, TRAIN_PER_FAMILY, VERSION, WORK


def key(t): return t['family'], json.dumps(t['p'], sort_keys=True)


def train_tasks(per_family=TRAIN_PER_FAMILY):
    used = {key(t) for sp, k in (('test', TEST_PER_FAMILY), ('audit', AUDIT_PER_FAMILY), ('dev', DEV_PER_FAMILY)) for t in tasks.split_tasks(sp, k)}; out = {f: [[], []] for f in GROUPS['train']}
    for f, half in out.items():
        for j in (0, 1):
            i = j
            while len(half[j]) < per_family // 2:
                t = tasks.make('train', f, i); i += 2
                if key(t) not in used: used.add(key(t)); half[j].append(t)
    return [out[f][i % 2][i // 2] for i in range(per_family) for f in GROUPS['train']]


def digest(T, work='six'):
    """SHA-256 over texts and exact answers; the answers enter with six significant digits, so that the last bit of a math library cannot change it"""
    return hashlib.sha256('\n'.join(json.dumps([t['family'], t['index'], t['variant'], f"{t['x_lo']:.6g}", f"{t['x_hi']:.6g}", tasks.prompt(t, work)], ensure_ascii=False) for t in T).encode()).hexdigest()


def rows(T, work='six'):
    return [dict(data_source='apx', prompt=[dict(role='user', content=tasks.prompt(t, work))], ability='engineering', reward_model=dict(style='rule', ground_truth=json.dumps(dict(x_lo=t['x_lo'], x_hi=t['x_hi']))),
                 extra_info=dict(index=n, split=t['split'], family=t['family'], task=t['index'])) for n, t in enumerate(T)]


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--work', required=True, choices=list(WORK)); a = ap.parse_args(); d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    man = dict(version=VERSION, work=a.work)
    for name, T in (('train', train_tasks()), ('dev', tasks.split_tasks('dev', DEV_PER_FAMILY))):
        r = rows(T, a.work); pd.DataFrame(r).to_parquet(d / f'{name}.parquet'); man[name] = dict(rows=len(r), sha256=digest(T, a.work))
    (d / 'manifest.json').write_text(json.dumps(man, indent=1)); print(json.dumps(man))


if __name__ == '__main__': main()
