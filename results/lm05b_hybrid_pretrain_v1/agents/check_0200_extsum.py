import re, ast, sys
L = open(sys.argv[1], encoding='utf-8').read().splitlines()
R = {}
for l in L:
    m = re.match(r'^(\d+) (\w+) nll ([\d.]+) \| logz ([\d.]+) \| logit max ([\d.-]+) min ([\d.-]+)', l)
    if m:
        R.setdefault(m.group(2), {})[int(m.group(1))] = {'nll': float(m.group(3)), 'logz': float(m.group(4)), 'lmax': float(m.group(5)), 'lmin': float(m.group(6))}
        continue
    m = re.match(r'^(\d+) (\w+) attn max_logit plain (\{.*?\}) \| doc-masked (\{.*?\}) \| head-max mean \(doc\) (\{.*?\}) \| p99.9 \(doc\) (\{.*?\})', l)
    if m:
        d = R[m.group(2)][int(m.group(1))]
        d['mx'] = ast.literal_eval(m.group(3)); d['hm'] = ast.literal_eval(m.group(5)); d['p999'] = ast.literal_eval(m.group(6))
        continue
    m = re.match(r'^(\d+) (\w+) sink plain (\{.*?\}) \| doc-start sink (\{.*?\})', l)
    if m:
        d = R[m.group(2)][int(m.group(1))]
        d['sink'] = ast.literal_eval(m.group(3)); d['dsink'] = ast.literal_eval(m.group(4))
        continue
    m = re.match(r'^(\d+) (\w+) decay_mean (\{.*?\})', l)
    if m:
        R[m.group(2)][int(m.group(1))]['decay0'] = ast.literal_eval(m.group(3)).get('L00_G')
steps = sorted({s for v in R.values() for s in v})
a, b = steps[0], steps[-1]
print('domain | nll %d->%d | logz | logit max | attn max logit per layer (b) | largest change | L03 L11 L19 max | L19 sink plain | L0 decay mean' % (a, b))
for name, v in R.items():
    x, y = v[a], v[b]
    ch = {k: round(y['mx'][k] - x['mx'][k], 1) for k in y['mx']}
    kmax = max(ch, key=lambda k: ch[k])
    print('%s | %.4f->%.4f | %.2f->%.2f | %.1f->%.1f | max %.1f (%s) | +%.1f %s | %.1f/%.1f/%.1f -> %.1f/%.1f/%.1f | %.3f->%.3f | %.3f->%.3f' % (name, x['nll'], y['nll'], x['logz'], y['logz'], x['lmax'], y['lmax'], max(y['mx'].values()), max(y['mx'], key=lambda k: y['mx'][k]), ch[kmax], kmax, x['mx']['L03_A'], x['mx']['L11_A'], x['mx']['L19_A'], y['mx']['L03_A'], y['mx']['L11_A'], y['mx']['L19_A'], x['sink']['L19_A'], y['sink']['L19_A'], x['decay0'], y['decay0']))
allmax = max((max(v[b]['mx'].values()), n) for n, v in R.items())
allch = max((max(v[b]['mx'][k] - v[a]['mx'][k] for k in v[b]['mx']), n) for n, v in R.items())
print('overall max attention logit at %d: %.1f (%s); largest 1000-step rise %.1f (%s)' % (b, allmax[0], allmax[1], allch[0], allch[1]))
print('L23 max over domains: %d %.1f -> %d %.1f' % (a, max(v[a]['mx']['L23_A'] for v in R.values()), b, max(v[b]['mx']['L23_A'] for v in R.values())))
print('positive logit max over domains: %d %.1f -> %d %.1f' % (a, max(v[a]['lmax'] for v in R.values()), b, max(v[b]['lmax'] for v in R.values())))

