"""FinQA probe 4: label-consistency categories, page-retrieval difficulty (BM25 within company), L* estimate.
python finqa_probe4.py RAW OUT"""
import json, sys, re, math, collections, random
RAW, OUT = sys.argv[1], sys.argv[2]
sp = {s: json.load(open(f"{RAW}/raw/{s}.json")) for s in ['train', 'dev', 'test']}
def cellnum(c):
    c = str(c).replace('$', '').replace(',', '').replace('%', '').strip(); neg = c.startswith('-') or (c.startswith('(') and c.endswith(')'))
    c = c.strip('()-').strip()
    try: v = float(c.split()[0]); return -v if neg else v
    except (ValueError, IndexError): return None
cat = collections.Counter()
for x in sp['train']:
    a = x['qa']; g = a['exe_ans']; s = str(a.get('answer', '')).strip()
    if isinstance(g, str): cat['yesno'] += 1; continue
    v = cellnum(s)
    if not s: cat['answer_empty'] += 1; continue
    if v is None: cat['answer_unparsable'] += 1; continue
    pct = '%' in s
    G = g * 100 if pct else g
    def near(u, w, rel): return abs(u - w) <= rel * max(abs(w), 1e-9) + 1e-9
    if near(v, G, 0.005): cat['match_0.5pct'] += 1
    elif near(v, G, 0.05) or abs(v - G) < 0.051: cat['match_rounding_5pct'] += 1
    elif near(-v, G, 0.05) or abs(-v - G) < 0.051: cat['sign_flip'] += 1
    elif near(v, g * 100, 0.05) or near(v, g / 100, 0.05) or near(v, g * 1000, 0.05) or near(v, g / 1000, 0.05) or near(v, g*1e6, 0.05) or near(v, g/1e6, 0.05): cat['scale_diff'] += 1
    else: cat['other_mismatch'] += 1
tokre = re.compile(r"[a-z]+|\d[\d.,]*")
def toks(s): return tokre.findall(s.lower())
pages = {}
for x in sp['train']: pages.setdefault(x['filename'], x)
def ptext(x): return ' '.join(x['pre_text'] + x['post_text']) + ' ' + ' '.join(' '.join(r) for r in x['table'])
by_comp = collections.defaultdict(list)
for fn in pages: by_comp[fn.split('/')[0]].append(fn)
TF = {fn: collections.Counter(toks(ptext(x))) for fn, x in pages.items()}
LEN = {fn: sum(c.values()) for fn, c in TF.items()}
_C = {}
def bm25_rank(q, comp, gold, year=None):
    key = (comp, year)
    if key not in _C:
        cands = [f for f in by_comp[comp] if year is None or f.split('/')[1] == year]
        _C[key] = (cands, sum(LEN[f] for f in cands) / len(cands), collections.Counter(t for f in cands for t in TF[f]))
    cands, avg, df = _C[key]; N = len(cands)
    sc = []
    for f in cands:
        s = 0
        for t in set(toks(q)):
            if t not in TF[f]: continue
            idf = math.log(1 + (N - df[t] + .5) / (df[t] + .5)); tf = TF[f][t]
            s += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * LEN[f] / avg))
        sc.append((s, f))
    sc.sort(reverse=True)
    return [f for _, f in sc].index(gold) + 1, N
RY = {}; R = collections.Counter(); Ry = collections.Counter(); ncand = []; ncy = []
for x in sp['train']:
    fn = x['filename']; comp, year = fn.split('/')[:2]
    r, n = bm25_rank(x['qa']['question'], comp, fn); R[min(r, 6)] += 1; ncand.append(n)
    r2, n2 = bm25_rank(x['qa']['question'], comp, fn, year); Ry[min(r2, 6)] += 1; ncy.append(n2); RY[x['id']] = r2
def lstar(x, r_year):
    a = x['qa']; gi = a['gold_inds']
    tk = sorted(int(k.split('_')[1]) for k in gi if k.startswith('text'))
    tb = [k for k in gi if k.startswith('table')]
    L = 1 + (1 if r_year > 3 else 0)
    L += len({i // 8 for i in tk})
    if tb: L += 1 + math.ceil(len(tb) / 3)
    steps = len(re.findall(r"\w+\(", a['program']))
    L += 1 if steps >= 1 and not (steps == 1 and a['program'].startswith('table_')) else 0
    return L + 1
LS = collections.Counter(); LSl = []
for x in sp['train']:
    fn = x['filename']; comp, year = fn.split('/')[:2]
    r2 = RY[x['id']]
    l = lstar(x, r2); LS[l] += 1; LSl.append(l)
comp_q = collections.defaultdict(list)
for x, l in zip(sp['train'], LSl): comp_q[x['filename'].split('/')[0]].append((x['filename'], l))
rng = random.Random(0); sess = {}
for K in (2, 3):
    vals = []
    for c, lst in comp_q.items():
        for _ in range(max(1, len(lst) // K)):
            pick = {}
            for fn, l in rng.sample(lst, len(lst)):
                if fn not in pick: pick[fn] = l
                if len(pick) == K: break
            if len(pick) == K: vals.append(sum(pick.values()))
    vals.sort(); sess[K] = {'n': len(vals), 'mean': round(sum(vals) / len(vals), 2), 'p10': vals[len(vals)//10], 'p50': vals[len(vals)//2], 'p90': vals[9*len(vals)//10]}
ncand.sort(); ncy.sort()
out = {'answer_vs_exe_train': dict(cat), 'bm25_rank_company': dict(sorted(R.items())), 'bm25_rank_company_year': dict(sorted(Ry.items())),
       'cands_company': {'p10': ncand[len(ncand)//10], 'p50': ncand[len(ncand)//2], 'p90': ncand[9*len(ncand)//10]},
       'cands_company_year': {'p10': ncy[len(ncy)//10], 'p50': ncy[len(ncy)//2], 'p90': ncy[9*len(ncy)//10]},
       'Lstar_single_hist': dict(sorted(LS.items())), 'Lstar_single_mean': round(sum(LSl)/len(LSl), 2), 'Lstar_session': sess}
json.dump(out, open(OUT, 'w')); print(json.dumps(out))
