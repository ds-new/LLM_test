"""可信端 parquet；只把 render_prompt(public) 送模型。"""
import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rl.harness import numpy_compat  # noqa: F401  R6
from rl.make_eval_sets import FAMILIES, fingerprint, validate
from rl.harness.runtime import configure
from rl.harness.prompt import render_prompt
from rl.harness.eval import source_manifest


def check_seeds(train, manifests):
    seeds = [r['seed'] for r in train]
    if any(type(s) is not int or not 0 <= s < 10**9 for s in seeds):
        raise ValueError('训练种子不在训练段')
    for m in manifests:
        validate(m, seeds)


def max_prompt_length():
    """D4：与 launch 同一来源（MAX_PROMPT_LENGTH 环境变量，否则 configs/defaults.json，3584）。"""
    default = json.loads((Path(__file__).resolve().parent/'configs'/'defaults.json').read_text())['max_prompt_length']
    return int(os.getenv('MAX_PROMPT_LENGTH', default))


def generate_row(ref_split):
    ref, split = ref_split
    from rl.autodl.reward.reward_fn import reconstruct
    start = time.monotonic()
    task = reconstruct(ref)
    return dict(prompt=render_prompt(task['public']),data_source=ref['family'],
                reward_model=dict(style='rule',ground_truth=json.dumps(ref,sort_keys=True)),
                extra_info=dict(split=split), generation_wall_s=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--eval-dir',type=Path,default=Path('rl/eval_sets'))
    p.add_argument('--count',type=int,default=6000)
    p.add_argument('--workers',type=int,default=None,help='默认按本机物理核探测（R2_GEN_WORKERS 可覆盖）')
    p.add_argument('--tokenizer',required=True)
    a = p.parse_args()
    if a.count <= 0 or a.count%15:
        p.error('count 必须是 15 的正倍数')
    if a.workers is None:
        from rl.autodl.hardware import cpu_workers
        a.workers = cpu_workers()
    limit = max_prompt_length()
    configure()
    from tasks.generators.common import VERSION, sample_seeds
    manifests = [json.loads((a.eval_dir/(s+'.json')).read_text()) for s in ('dev','test','ood')]
    for m in manifests:
        if m['key_fingerprint'] != fingerprint() or (m['key_kind']=='trusted-key' and os.getenv('R2_REQUIRE_SECRET')!='1'):
            raise ValueError('评测清单与可信密钥不匹配')
    train = [dict(family=f,difficulty=d,seed=s) for f in FAMILIES for d in range(1,6) for s in sample_seeds('train',f,d,a.count//15)]
    check_seeds(train, manifests)
    dev, counts = [], Counter()
    for row in manifests[0]['samples']:
        key = row['family'],row['difficulty']
        if counts[key] < 2:
            dev.append({k:row[k] for k in ('family','difficulty','seed')})
            counts[key] += 1
    if len(dev)!=30:
        raise ValueError('dev 必须每格至少两题')
    a.out.mkdir(parents=True,exist_ok=False)
    from transformers import AutoTokenizer
    import pyarrow as pa
    import pyarrow.parquet as pq
    import numpy as np
    tok = AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False)
    audit = dict(source=source_manifest(),namespace=VERSION,key_fingerprint=fingerprint(),max_prompt_length=limit,splits={})
    for split, rows in [('train',train),('dev',dev)]:
        refs = [dict(r,namespace=VERSION,key_fingerprint=fingerprint()) for r in rows]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            generated = list(pool.map(generate_row,[(r,split) for r in refs]))
        lengths = [len(tok.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True)) for r in generated]
        audit['splits'][split] = dict(count=len(rows),token_p99=float(np.percentile(lengths,99)),token_max=max(lengths),
            generation_wall_sum_s=sum(r.pop('generation_wall_s') for r in generated),references=refs)
        (a.out/'manifest.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
        if max(lengths)>limit:
            raise ValueError('题面超过上下文限制，见 manifest；禁止截断/跳过，增大 MAX_PROMPT_LENGTH 后新目录重跑')
        pq.write_table(pa.Table.from_pylist(generated),a.out/(split+'.parquet'))
    print(json.dumps({s:{k:v for k,v in x.items() if k!='references'} for s,x in audit['splits'].items()}))

if __name__=='__main__':
    main()
