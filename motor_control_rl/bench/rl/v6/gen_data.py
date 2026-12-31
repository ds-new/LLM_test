"""S4 出题与训练数据（v6）。可信端；只把 rl.v6.prompt.render_prompt(public, 条件) 送模型。

用法（AutoDL，trusted 根目录，正式密钥；见 README_AUTODL 的 v6 节）：
  R2_CACHE_DIR=<训练缓存> python -m rl.v6.gen_data --out <R2_DATA_DIR> --eval-dir rl/eval_sets_v6 --tokenizer <模型目录>
流程：
1. 训练行与 train-val（V36）：tasks.training_refs(per_cell, val_per_cell)，默认每族每档 400 + 2（6000 + 30）；
   与 dev/test/OOD 清单的种子逐一核对不交叉（validate_manifest(train_seeds)），引用集合两两不交。
2. 出题：进程池调用 tasks.generate（写训练缓存）；每题一行写出题账本 generation.jsonl（uid、族档、出题 L3 次数、墙钟），
   可断点续跑（已记账的 uid 跳过；缓存命中记 0 次）。出题成本不计入训练预算（规格 §7）。
3. 按提示变体 hi/lo/mf 各写 <out>/<变体>/{train,val}.parquet（V35：各条件用自己的提示）。ground_truth 只含可信引用；
   extra_info.split = train / trainval；prompt_variant 写入 extra_info。
4. manifest.json：任务集、密钥指纹、低保真级、模板版本、各变体各分区 token p99/max（--tokenizer）、训练/验证任务集摘要、
   平台指纹（V43）、生成器配置摘要、判分源码与 rl/v6 源码哈希、出题 L3 汇总、max_prompt_length（V38，默认 4096）。
   任一变体 token_max > max_prompt_length 即失败（不截断、不跳过）。
训练缓存只含训练分区题（V36/V30）；评测缓存由 rl.v6.make_eval_sets 写到另一个目录。
"""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl.harness import numpy_compat  # noqa: F401  R6
from rl.v6 import tasks, prompt as P, fidelity

VARIANT_CONDITION = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}   # mf 两个条件同一文本（prompt.VARIANT_OF）
DEFAULT_PER_CELL = 400
DEFAULT_VAL_PER_CELL = 2


def max_prompt_length():
    from rl.v6.settings import max_prompt_length as limit      # V67：只许 4096 或统一放宽值 5120
    return limit()


def rl_v6_sources(root=None):
    root = Path(__file__).resolve().parents[2] if root is None else Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / 'rl' / 'v6').glob('*.py')) + [root / 'rl' / 'v6' / 'PREREG_v6.json']}


def _generate(ref):
    tasks.configure()
    start = time.monotonic()
    task, calls = tasks.generate(ref)
    return tasks.uid(ref), calls, time.monotonic() - start, tasks.task_digest(task)


def check_partitions(train, val, manifests):
    seeds = [r['seed'] for r in train + val]
    for m in manifests:
        tasks.validate_manifest(m, seeds)
    key = lambda r: (r['family'], r['difficulty'], r['seed'])
    if set(map(key, train)) & set(map(key, val)):
        raise ValueError('train 与 train-val 重叠')
    evals = {(r['family'], r['difficulty'], r['seed']) for m in manifests for r in m['samples']}
    if (set(map(key, train)) | set(map(key, val))) & evals:
        raise ValueError('训练题与评测题重叠')


def generate_all(refs, ledger_path, workers=1):
    """出题（断点续跑）：返回 {uid: (l3_calls, task_digest)}。"""
    ledger_path = Path(ledger_path)
    done = {}
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[r['uid']] = (r['l3_calls'], r['task_digest'])
    pending = [r for r in refs if tasks.uid(r) not in done]
    if pending:
        mapper = map if workers <= 1 else ProcessPoolExecutor(max_workers=workers).map
        with ledger_path.open('a') as f:
            for ref, (uid, calls, wall, digest) in zip(pending, mapper(_generate, pending)):
                f.write(json.dumps(dict(uid=uid, family=ref['family'], difficulty=ref['difficulty'], split=tasks.split_of(ref['seed']),
                                        l3_calls=calls, wall_s=wall, task_digest=digest)) + '\n')
                f.flush(); os.fsync(f.fileno())
                done[uid] = (calls, digest)
    return done


def build_rows(refs, split, variant):
    condition = VARIANT_CONDITION[variant]
    rows = []
    for ref in refs:
        task = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)
        rows.append(dict(prompt=P.render_prompt(task['public'], condition), data_source=ref['family'],
                         reward_model=dict(style='rule', ground_truth=json.dumps(ref, sort_keys=True)),
                         extra_info=dict(split=split, prompt_variant=variant)))
    return rows


def token_lengths(rows, tokenizer):
    if tokenizer is None:                       # 只供云端测试：字符数，不能用于正式 launch（launch 检查 kind）
        return [sum(len(m['content']) for m in r['prompt']) for r in rows], 'chars'
    return [_n_tokens(tokenizer.apply_chat_template(r['prompt'], tokenize=True, add_generation_prompt=True)) for r in rows], 'tokens'


def _n_tokens(ids):
    """V91：apply_chat_template(tokenize=True) 在不同 transformers 版本下返回 list 或带 input_ids 的映射；
    对映射直接取 len 得到的是键数，长度检查会形同虚设。这里统一取 input_ids，并拒绝认不出的返回类型。"""
    if hasattr(ids, 'keys'):
        ids = ids['input_ids']
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        if len(ids) != 1:
            raise ValueError('apply_chat_template 返回了多条序列，无法计长度')
        ids = ids[0]
    if not isinstance(ids, (list, tuple)) or not all(isinstance(t, int) for t in ids):
        raise ValueError(f'apply_chat_template 返回类型无法计 token 数：{type(ids).__name__}')
    return len(ids)


def write_rows(rows, path, fmt):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == 'parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), path.with_suffix('.parquet'))
    else:
        path.with_suffix('.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def _l3_ready():
    from rl.v6 import l3check
    l3check.ensure('gen_data')                  # V88：出题前确认 L3 可用（每进程一次；不进出题账本）


def run(out, eval_dir, per_cell=DEFAULT_PER_CELL, val_per_cell=DEFAULT_VAL_PER_CELL, tokenizer=None, workers=1,
        fmt='parquet', key_kind='trusted-key'):
    import numpy as np
    tasks.configure()
    if key_kind == 'trusted-key' and os.getenv('R2_REQUIRE_SECRET') != '1':
        raise ValueError('正式数据要求 R2_REQUIRE_SECRET=1')
    manifests = [json.loads((Path(eval_dir) / (s + '.json')).read_text()) for s in tasks.EVAL_SPLITS]
    for m in manifests:
        if m['key_kind'] != key_kind:
            raise ValueError('评测清单密钥标签与本次数据不一致')
    train, val = tasks.training_refs(per_cell, val_per_cell)
    check_partitions(train, val, manifests)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    _l3_ready()
    generated = generate_all(train + val, out / 'generation.jsonl', workers)
    limit = max_prompt_length()
    from tasks.generators_v6 import _guard
    from rl.v6 import audit
    lo = fidelity.lo_level()
    manifest = dict(taskset='r2m1-v6', namespace=tasks.NAMESPACE, key_kind=key_kind, key_fingerprint=tasks.fingerprint(),
                    lo_level=lo, max_prompt_length=limit, per_cell=per_cell, val_per_cell=val_per_cell,
                    templates={v: P.template_version(v) for v in P.VARIANTS}, parser='parse-v6',
                    eval_manifest_sha256={m['split']: hashlib.sha256(tasks.dumps(m).encode()).hexdigest() for m in manifests},
                    platform=tasks.platform_fingerprint(), generator_config_digest=_guard.config_digest(),
                    scorer_sources=tasks.scorer_sources(), rl_v6_sources=rl_v6_sources(),
                    generation=audit.generation_totals(out / 'generation.jsonl'),
                    task_set_digest={name: tasks.task_set_digest_from([(r, generated[tasks.uid(r)][1]) for r in refs])
                                     for name, refs in (('train', train), ('val', val))},
                    references={'train_count': len(train), 'val': val}, variants={})
    problems = []
    for variant in P.VARIANTS:
        stats = {}
        for split_name, refs, split in (('train', train, 'train'), ('val', val, 'trainval')):
            rows = build_rows(refs, split, variant)
            lengths, kind = token_lengths(rows, tokenizer)
            stats[split_name] = dict(count=len(rows), length_kind=kind, p99=float(np.percentile(lengths, 99)), max=max(lengths),
                                     families=dict(Counter(r['data_source'] for r in rows)))
            if kind == 'tokens' and max(lengths) > limit:
                problems.append(f'{variant}/{split_name} token_max={max(lengths)} > {limit}')
            write_rows(rows, out / variant / split_name, fmt)
        manifest['variants'][variant] = stats
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if problems:
        raise ValueError('题面超过上下文限制（禁止截断/跳过；增大 MAX_PROMPT_LENGTH 后新目录重跑）：' + '; '.join(problems))
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--eval-dir', type=Path, default=Path('rl/eval_sets_v6'))
    p.add_argument('--per-cell', type=int, default=DEFAULT_PER_CELL)
    p.add_argument('--val-per-cell', type=int, default=DEFAULT_VAL_PER_CELL)
    p.add_argument('--tokenizer', required=True, help='模型目录（正式必须给）；"none" 只用于云端测试（字符数）')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--format', choices=('parquet', 'jsonl'), default='parquet')
    p.add_argument('--key-kind', choices=('trusted-key', 'test-key'), default='trusted-key')
    a = p.parse_args()
    if a.workers is None:
        from rl.autodl.hardware import cpu_workers
        a.workers = cpu_workers()
    tok = None
    if a.tokenizer != 'none':
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=False)
    m = run(a.out, a.eval_dir, a.per_cell, a.val_per_cell, tok, a.workers, a.format, a.key_kind)
    print(json.dumps({v: s for v, s in m['variants'].items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
