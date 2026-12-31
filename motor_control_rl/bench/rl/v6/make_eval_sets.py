"""v6 评测清单与评测集出题（S4）。可信端；清单与评测缓存都不进策略包或训练进程。

  python -m rl.v6.make_eval_sets --out rl/eval_sets_v6 --key-kind trusted-key            # 只写种子清单（不出题）
  R2_CACHE_DIR=<评测缓存> python -m rl.v6.make_eval_sets --out rl/eval_sets_v6 --generate  # 再出题（AutoDL，V43）

规模（V42）：dev 每格 20、test 调参题每格 80 其余 40、OOD 每格 20；--per-cell N 只供云端小规模测试（每格 N 题）。
出题后写 <out>/generation_<split>.json：任务集摘要、平台指纹（V43：出题与判分同平台）、生成器配置摘要、出题 L3 汇总；
评测入口（rl.v6.eval）核对任务集摘要与平台指纹。评测缓存目录必须与训练缓存目录不同（V36）。
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl.harness import numpy_compat  # noqa: F401
from rl.v6 import tasks


def _gen(ref):
    tasks.configure()
    task, calls = tasks.generate(ref)
    return calls, tasks.task_digest(task)


def write_manifests(out, key_kind, per_cell=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    written = {}
    for split in tasks.EVAL_SPLITS:
        cells = None if per_cell is None else {f: per_cell for f in tasks.FAMILIES}
        m = tasks.make_eval_manifest(split, key_kind, cells)
        path = out / (split + '.json')
        if path.exists() and json.loads(path.read_text()) != m:
            raise ValueError(f'{path} 已存在且不同，禁止覆盖')
        path.write_text(json.dumps(m, ensure_ascii=False, indent=1) + '\n')
        written[split] = len(m['samples'])
    return written


def generate(out, workers=1, train_cache=None):
    """评测集出题到当前 R2_CACHE_DIR（必须不同于训练缓存目录）。"""
    tasks.configure()
    cache = Path(os.environ['R2_CACHE_DIR']).resolve()
    if train_cache is not None and cache == Path(train_cache).resolve():
        raise ValueError('评测缓存不得与训练缓存同目录（V36）')
    from tasks.generators_v6 import _guard
    from rl.v6 import l3check
    l3check.ensure('make_eval_sets')            # V88：出题前确认 L3 可用
    report = {}
    for split in tasks.EVAL_SPLITS:
        m = tasks.validate_manifest(json.loads((Path(out) / (split + '.json')).read_text()))
        refs = [tasks.make_ref(r['family'], r['difficulty'], r['seed']) for r in m['samples']]
        mapper = map if workers <= 1 else ProcessPoolExecutor(max_workers=workers).map
        results = list(mapper(_gen, refs))
        digest = tasks.task_set_digest_from(list(zip(refs, (d for _, d in results))))
        g = dict(split=split, n=len(refs), task_set_digest=digest, platform=tasks.platform_fingerprint(),
                 generator_config_digest=_guard.config_digest(), scorer_sources=tasks.scorer_sources(),
                 generation_l3_calls=sum(c for c, _ in results),
                 generation_l3_by_family={f: sum(c for r, (c, _) in zip(refs, results) if r['family'] == f) for f in tasks.FAMILIES})
        (Path(out) / f'generation_{split}.json').write_text(json.dumps(g, ensure_ascii=False, indent=1) + '\n')
        report[split] = g
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('rl/eval_sets_v6'))
    p.add_argument('--key-kind', choices=('test-key', 'trusted-key'), default='trusted-key')
    p.add_argument('--per-cell', type=int, default=None, help='只供云端测试：每格 N 题')
    p.add_argument('--generate', action='store_true')
    p.add_argument('--train-cache', default=os.environ.get('R2_TRAIN_CACHE_DIR'))
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    if not os.environ.get('R2_SECRET_PATH'):
        p.error('必须显式设置 R2_SECRET_PATH')
    if a.key_kind == 'trusted-key' and os.environ.get('R2_REQUIRE_SECRET') != '1':
        p.error('正式版要求 R2_REQUIRE_SECRET=1')
    tasks.configure()
    print(json.dumps(write_manifests(a.out, a.key_kind, a.per_cell)))
    if a.generate:
        print(json.dumps({s: {k: v for k, v in g.items() if k in ('n', 'task_set_digest', 'generation_l3_calls')}
                          for s, g in generate(a.out, a.workers, a.train_cache).items()}))


if __name__ == '__main__':
    main()
