"""FinQA raw stats (r2 env design probe). Usage: python3 finqa_stats.py RAW_DIR OUT_JSON
Light: json load + regex; no tokenizer here."""
import json, re, sys, collections, statistics as st
RAW, OUT = sys.argv[1], sys.argv[2]
def nums(s):
    out = []
    for m in re.finditer(r"\d[\d,]*\.?\d*", s):
        t = m.group(0).rstrip('.').replace(',', '')
        try: out.append(float(t))
        except ValueError: pass
    return out
def argval(a):
    a = a.strip()
    if a.startswith('const_'):
        v = a[6:]; return ('const', -1.0 if v == 'm1' else float(v))
    if a.startswith('#'): return ('ref', int(a[1:]))
    t = a.replace('%', '').replace(',', '').replace('$', '')
    try: return ('num', float(t))
    except ValueError: return ('row', a)
def split_prog(p):
    return re.findall(r"(\w+)\(([^)]*)\)", p)
def cellnum(c):
    c = c.replace('$', '').replace(',', '').replace('%', '').strip()
    neg = c.startswith('(') and c.endswith(')')
    c = c.strip('()').strip()
    try: v = float(c); return -v if neg else v
    except ValueError: return None
def run(prog, table):
    res = []
    for op, args in split_prog(prog):
        a = [x.strip() for x in args.split(',')]
        def v(x):
            k, y = argval(x)
            if k == 'ref': return res[y]
            if k in ('num', 'const'): return y
            raise ValueError(x)
        if op.startswith('table_'):
            row = next((r for r in table if r and r[0].strip().lower() == a[0].lower()), None)
            if row is None: raise ValueError('row')
            xs = [cellnum(c) for c in row[1:]]; xs = [x for x in xs if x is not None]
            r = {'table_sum': sum, 'table_average': lambda z: sum(z) / len(z), 'table_max': max, 'table_min': min}[op](xs)
        else:
            x, y = v(a[0]), v(a[1])
            r = {'add': x + y, 'subtract': x - y, 'multiply': x * y, 'divide': x / y if y else float('nan'),
                 'exp': x ** y if abs(y) < 50 else float('nan'), 'greater': 'yes' if x > y else 'no'}[op]
        res.append(r)
    return res
def close(a, b):
    if isinstance(a, str) or isinstance(b, str): return str(a).lower() == str(b).lower()
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))
stats = {}; samples = {}; pages_all = collections.defaultdict(set)
for split in ['train', 'dev', 'test', 'private_test']:
    try: data = json.load(open(f"{RAW}/raw/{split}.json"))
    except FileNotFoundError: continue
    S = collections.Counter(); H = collections.defaultdict(list)
    pages = set(); comps = set(); cy = set()
    for x in data:
        fn = x['filename']; comp, year = fn.split('/')[0], fn.split('/')[1]
        pages.add(fn); comps.add(comp); cy.add((comp, year)); pages_all[comp].add((split, fn))
        qa = x.get('qa') or {}
        text = x['pre_text'] + x['post_text']; tab = x['table']
        H['n_text_sent'].append(len(text)); H['tab_rows'].append(len(tab)); H['tab_cols'].append(max(len(r) for r in tab) if tab else 0)
        page_chars = sum(len(s) for s in text) + sum(len(' | '.join(r)) for r in tab)
        H['page_chars'].append(page_chars)
        if 'program' not in qa: S['no_program'] += 1; continue
        gi = qa.get('gold_inds') or {}
        kt = [k for k in gi if k.startswith('text')]; kb = [k for k in gi if k.startswith('table')]
        S['gold_' + ('both' if kt and kb else 'table' if kb else 'text' if kt else 'none')] += 1
        H['n_gold'].append(len(gi)); H['n_gold_text'].append(len(kt)); H['n_gold_table'].append(len(kb))
        steps = split_prog(qa['program']); H['n_steps'].append(len(steps))
        for op, _ in steps: S['op_' + op] += 1
        ea = qa.get('exe_ans')
        S['ans_yesno' if isinstance(ea, str) else 'ans_num'] += 1
        ans = str(qa.get('answer', ''))
        S['answer_has_pct'] += '%' in ans
        try:
            r = run(qa['program'], tab); S['prog_exec_ok'] += 1; S['prog_matches_exe_ans'] += close(r[-1], ea)
        except Exception: S['prog_exec_fail'] += 1
        an = cellnum(ans) if ans else None
        if an is not None and not isinstance(ea, str):
            ok = close(an, ea) or close(an, ea * 100) or abs(an - round(ea * (100 if '%' in ans else 1), 2)) < 0.011 * max(1, abs(an)) or abs(an - ea * (100 if '%' in ans else 1)) <= 0.006 * max(1, abs(an))
            S['answer_vs_exe_checked'] += 1; S['answer_vs_exe_mismatch'] += not ok
        gold_txt = ' '.join(gi.values())
        gnum = nums(gold_txt); tnum = [cellnum(c) for r in tab for c in r[1:]]; snum = nums(' '.join(text))
        for op, args in steps:
            for a in args.split(','):
                k, v = argval(a)
                if k != 'num': continue
                S['arg_num'] += 1
                ing = any(abs(v - g) < 1e-6 for g in gnum); S['arg_in_gold'] += ing
                intab = any(t is not None and abs(abs(v) - abs(t)) < 1e-6 for t in tnum); S['arg_in_table'] += intab
                intext = any(abs(v - g) < 1e-6 for g in snum); S['arg_in_text'] += intext
                S['arg_in_neither'] += not (intab or intext)
        if not qa.get('gold_inds'): S['no_gold_inds'] += 1
        if split in ('train', 'test') and len(samples.get(split, [])) < 400:
            samples.setdefault(split, []).append({'id': x['id'], 'q': qa['question'], 'program': qa['program'], 'exe_ans': ea,
                                                  'answer': ans, 'gold_inds': gi, 'n_steps': len(steps), 'table_head': tab[:3]})
    def summ(v):
        v = sorted(v); n = len(v)
        return {'mean': round(sum(v) / n, 2), 'p10': v[n // 10], 'p50': v[n // 2], 'p90': v[9 * n // 10], 'max': v[-1]} if n else None
    hist = {k: dict(sorted(collections.Counter(v).items())) for k, v in H.items() if k in ('n_steps', 'n_gold', 'n_gold_text', 'n_gold_table')}
    stats[split] = {'n': len(data), 'pages': len(pages), 'companies': len(comps), 'company_years': len(cy),
                    'counts': dict(S), 'dist': {k: summ(v) for k, v in H.items()}, 'hist': hist}
sp = collections.defaultdict(set); sc = collections.defaultdict(set)
for comp, s in pages_all.items():
    for split, fn in s: sp[split].add(fn); sc[split].add(comp)
stats['overlap'] = {f"{a}&{b}": {'pages': len(sp[a] & sp[b]), 'companies': len(sc[a] & sc[b])}
                    for a in sp for b in sp if a < b}
ppc = sorted(len({fn for _, fn in s}) for s in pages_all.values())
stats['pages_per_company_all_splits'] = {'n_comp': len(ppc), 'p10': ppc[len(ppc) // 10], 'p50': ppc[len(ppc) // 2], 'p90': ppc[9 * len(ppc) // 10], 'max': ppc[-1]}
ycount = collections.Counter()
for comp, s in pages_all.items():
    ys = collections.Counter(fn.split('/')[1] for fn in {f for _, f in s})
    for y, c in ys.items(): ycount[min(c, 10)] += 1
stats['pages_per_company_year_hist'] = dict(sorted(ycount.items()))
json.dump({'stats': stats, 'samples': samples}, open(OUT, 'w'), ensure_ascii=False)
print(json.dumps(stats, ensure_ascii=False)[:7000])
