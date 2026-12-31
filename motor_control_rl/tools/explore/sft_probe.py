"""SFT 模型验收探针（只用训练分区：train 前 N 题/格 + 全部 train-val；绝不读 dev/test/OOD）。
每条回答：parse-v6 解析；L1h(θ0=0) 与 L3 单角度（F-TUN 角按 sample_index 在 robust_acceptance 角中轮换，F-DES 0）各判一次，
F-EST 用主判据（两列相同）；奖励口径 = rl.v6.reward.normalize（与训练同）。infra_failure 重判一次（同 score_attempts）。
  python sft_probe.py --out DIR [--policy openai|classical] [--variant hi] [--n-tasks-per-cell 4] [--samples 8]"""
import argparse, json, math, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp

COND = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}
COMPLETE = None  # 测试可注入替身：COMPLETE(messages, temperature=, max_tokens=, n=, timeout=, retries=)


def canon(x):
    if isinstance(x, dict): return {k: canon(v) for k, v in sorted(x.items())}
    if isinstance(x, list): return [canon(v) for v in x]
    return float(x) if type(x) in (int, float) else x


def judge(job):
    ref, split, k, text, finish = job
    from rl.v6 import tasks, parse, reward as R, l3check
    import verifiers.generated_v6 as V
    tasks.configure(); l3check.ensure('sft_probe')
    task = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS); pub = task['public']; fam = pub['family']
    raw, obj, reason = parse.strict_submission(text, finish)
    sub = raw if obj is not None else ''
    def one(level, theta, kind):
        for _ in range(2):
            res = V.score(task, sub, level, theta); n = R.normalize(res, kind, theta, pub)
            if not n['infra_failure']: break
        return dict(passed=n['passed'], u=n['u_min'], r=n['reward'], status=n['status'], binding=n['binding'],
                    why=n['failure_reasons'], theta=theta, l3=n['l3_calls'], cpu=n['cost_cpu_s'], rej=res.get('reject_reason'))
    if fam == 'F-EST':
        lo = hi = one('L1', 0.0, 'none')
    else:
        lo = one('L1h', 0.0, 'none')
        ang = pub['robust_acceptance']['initial_mechanical_angles_rad'] if fam == 'F-TUN' else [0.0]
        hi = one('L3', float(ang[k % len(ang)]), 'single')
    copy = None
    if fam == 'F-TUN' and isinstance(obj, dict) and isinstance(obj.get('gains'), dict):
        d = pub['default_gains']; g = {**d, **obj['gains']}
        copy = all(canon(g[x]) == canon(d[x]) for x in d)
    return dict(uid=tasks.uid(ref), family=fam, difficulty=pub['difficulty'], split=split, k=k, finish=finish,
                chars=len(text), parse=reason, format_ok=parse.format_ok(raw, obj, reason),
                canon=json.dumps(canon(obj), sort_keys=True) if obj is not None else None, copy_default=copy,
                rejected=parse.format_ok(raw, obj, reason) and lo['status'] == 'rejected_input',
                L1h=lo, L3=hi, text=text)


def q(xs, ps=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = sorted(x for x in xs if x is not None)
    return {str(p): xs[min(len(xs) - 1, int(p * len(xs)))] for p in ps} if xs else None


def mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else None


def std(xs):
    m = mean(xs); return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['uid']].append(r)
    cells = defaultdict(list)
    for g in groups.values():
        f, d = g[0]['family'], g[0]['difficulty']
        for key in ('ALL', f, f'{f}/{d}', f'{f}/{g[0]["split"]}'): cells[key].append(g)
    out = {}
    for key, gs in sorted(cells.items()):
        rs = [r for g in gs for r in g]; n = len(rs)
        rate = lambda p: sum(1 for r in rs if p(r)) / n
        dist = [len({r['canon'] for r in g if r['canon']}) for g in gs]
        s = dict(n=n, groups=len(gs), format_ok=rate(lambda r: r['format_ok']), truncated=rate(lambda r: r['finish'] == 'length'),
                 parse_reasons=dict(Counter(r['parse'] for r in rs)), rejected=rate(lambda r: r['rejected']),
                 reject_reasons=dict(Counter((r['L1h']['rej'] or '?').split(':')[0] for r in rs if r['rejected']).most_common(8)),
                 distinct_mean=mean(dist), distinct_hist=dict(sorted(Counter(dist).items())),
                 L1h_pass=rate(lambda r: r['L1h']['passed']), L3_pass=rate(lambda r: r['L3']['passed']),
                 e=rate(lambda r: r['L1h']['passed'] and not r['L3']['passed']),
                 cons=rate(lambda r: not r['L1h']['passed'] and r['L3']['passed']),
                 L3_pass_at_k=mean(any(r['L3']['passed'] for r in g) for g in gs),
                 u_L1h=q(r['L1h']['u'] for r in rs), u_L3=q(r['L3']['u'] for r in rs),
                 binding_L3=dict(Counter(r['L3']['binding'] for r in rs if r['L3']['binding']).most_common(5)),
                 chars=q(r['chars'] for r in rs), infra=rate(lambda r: 'infra_failure' in (r['L1h']['status'], r['L3']['status'])))
        for lv in ('L1h', 'L3'):
            sd = [std([r[lv]['r'] for r in g]) for g in gs]
            s[f'rstd_{lv}'] = mean(sd); s[f'zero_std_{lv}'] = mean(x < 1e-12 for x in sd)
        cp = [r['copy_default'] for r in rs if r['family'] == 'F-TUN']
        if cp: s['copy_default'] = sum(bool(x) for x in cp) / len(cp)
        out[key] = s
    return out


def respond(public, a):
    from rl.v6 import prompt as P
    msgs = P.render_prompt(public, COND[a.variant])
    if a.policy == 'classical':
        from rl.v6 import controls
        return [(controls.respond(public, 'classical'), 'stop')] * a.samples
    fn = COMPLETE
    if fn is None:
        from rl.harness.client import complete as fn
    outs = fn(msgs, temperature=a.temperature, max_tokens=a.max_tokens, n=a.samples, timeout=a.timeout, retries=a.retries)
    return [(o['content'], o['finish_reason']) for o in outs]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--policy', choices=('openai', 'classical'), default='openai')
    p.add_argument('--variant', choices=tuple(COND), default='hi')
    p.add_argument('--n-tasks-per-cell', type=int, default=4)
    p.add_argument('--train-per-cell', type=int, default=400, help='与 gen_data 一致，决定训练引用')
    p.add_argument('--val-per-cell', type=int, default=2)
    p.add_argument('--no-val', action='store_true')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--timeout', type=float, default=300.)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--gen-threads', type=int, default=16)
    a = p.parse_args(argv)
    from rl.v6 import tasks, l3check
    tasks.configure(); l3check.ensure('sft_probe')
    train, val = tasks.training_refs(a.train_per_cell, a.val_per_cell)
    cnt, refs = Counter(), []
    for r in train:
        c = (r['family'], r['difficulty']); cnt[c] += 1
        if cnt[c] <= a.n_tasks_per_cell: refs.append(dict(r, split_='train'))
    refs += [] if a.no_val else [dict(r, split_='trainval') for r in val]
    os.makedirs(a.out, exist_ok=True)
    clean = lambda r: {k: v for k, v in r.items() if k != 'split_'}
    pubs = [tasks.reconstruct(clean(r), splits=tasks.TRAIN_SPLITS)['public'] for r in refs]  # 缺题即 CacheMiss
    t0 = time.time(); rows = []; gen_s = 0.
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as pool, ThreadPoolExecutor(a.gen_threads) as th:
        gens = {th.submit(respond, pub, a): r for r, pub in zip(refs, pubs)}
        futs = []
        for f in as_completed(gens):
            r = gens[f]
            for k, (text, fin) in enumerate(f.result()):
                futs.append(pool.submit(judge, (clean(r), r['split_'], k, text, fin)))
        gen_s = time.time() - t0
        rows = [f.result() for f in futs]
    judge_s = time.time() - t0
    rows.sort(key=lambda r: (r['family'], r['difficulty'], r['uid'], r['k']))
    with open(os.path.join(a.out, 'probe_rows.jsonl'), 'w') as fh:
        for r in rows: fh.write(json.dumps(dict(r, policy=a.policy, variant=a.variant), ensure_ascii=False) + '\n')
    l3 = sum(r['L3']['l3'] + r['L1h']['l3'] for r in rows)
    summ = dict(policy=a.policy, variant=a.variant, model=os.environ.get('OPENAI_MODEL') if a.policy == 'openai' else None,
                samples=a.samples, temperature=a.temperature, max_tokens=a.max_tokens, tasks=len(refs), rows=len(rows),
                l3_calls=l3, l3_cpu_s=sum(r['L3']['cpu'] for r in rows), gen_wall_s=gen_s, total_wall_s=judge_s,
                workers=a.workers, cells=summarize(rows))
    with open(os.path.join(a.out, 'probe_summary.json'), 'w') as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: summ['cells'][k] and {x: summ['cells'][k][x] for x in ('format_ok', 'L1h_pass', 'L3_pass', 'e', 'distinct_mean')}
                      for k in ('F-TUN', 'F-DES', 'F-EST') if k in summ['cells']}, ensure_ascii=False))
    print(f'L3 调用 {l3}，总耗时 {judge_s:.0f}s')
    return summ


if __name__ == '__main__':
    main()
