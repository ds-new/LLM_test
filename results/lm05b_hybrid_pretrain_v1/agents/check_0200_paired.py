import json, numpy as np, sys
d = json.load(open(sys.argv[1]))
b = d['res']['base']; NW = d['nw']
P = ['en_web', 'zh_web', 'code', 'math', 'wiki']
for v in [k for k in d['res'] if k != 'base']:
    r = d['res'][v]
    out = []
    for name in P:
        dd = [r['%s_%d' % (name, w)] - b['%s_%d' % (name, w)] for w in range(NW)]
        out.append('%s %.4f +- %.4f' % (name, np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)))
    dd = [np.mean([r['%s_%d' % (name, w)] - b['%s_%d' % (name, w)] for name in P]) for w in range(NW)]
    print(v, 'overall %.4f +- %.4f |' % (np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)), ' | '.join(out))

