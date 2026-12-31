import json, numpy as np
# Duplicate-document DiD at 22889 for the same 64 English val documents (11000 from dupnll_2155.json, 13000 from
# dupnll_0600.json, 14000 from dupnll_1010.json, 15000 from dupnll_1415.json, 16000 from dupnll_1820.json, 17000 from dupnll_2230.json, 18000 from dupnll_0235.json, 19000 from dupnll_0640.json, 20000 from dupnll_1045.json, 21000 from dupnll_1450.json, 22000 from dupnll_1900.json, 22889 from dupnll_2240.json).
D = '/root/autodl-tmp/lm05b_agents/'
src = {'11000': 'dupnll_2155.json', '13000': 'dupnll_0600.json', '14000': 'dupnll_1010.json', '15000': 'dupnll_1415.json', '16000': 'dupnll_1820.json', '17000': 'dupnll_2230.json', '18000': 'dupnll_0235.json', '19000': 'dupnll_0640.json', '20000': 'dupnll_1045.json', '21000': 'dupnll_1450.json', '22000': 'dupnll_1900.json', '22889': 'dupnll_2240.json'}
J = {s: json.load(open(D + f)) for s, f in src.items()}
ref = J['22889']
print('same 64 documents:', all(j['sel_dup'] == ref['sel_dup'] and j['sel_clean'] == ref['sel_clean'] for j in J.values()))
R = {s: J[s]['res'][s] for s in src}
for s in src:
    r = R[s]
    print(s, 'duplicated %.4f clean %.4f | gap token-weighted %.4f | gap per-doc mean %.4f' % (r['dup']['nll_per_token'], r['clean']['nll_per_token'], r['dup']['nll_per_token'] - r['clean']['nll_per_token'], np.mean(r['dup']['per_doc']) - np.mean(r['clean']['per_doc'])))
for a_, b_ in (('11000', '22889'), ('13000', '22889'), ('14000', '22889'), ('15000', '22889'), ('16000', '22889'), ('17000', '22889'), ('18000', '22889'), ('19000', '22889'), ('20000', '22889'), ('21000', '22889'), ('22000', '22889')):
    a, b = R[a_], R[b_]
    dd = np.array(b['dup']['per_doc']) - np.array(a['dup']['per_doc']); dc = np.array(b['clean']['per_doc']) - np.array(a['clean']['per_doc'])
    print('per-doc NLL change %s -> %s: duplicated %.4f (se %.4f), clean %.4f (se %.4f), difference-in-differences %.4f (se %.4f)' % (a_, b_, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), dc.mean(), dc.std(ddof=1) / np.sqrt(len(dc)), dd.mean() - dc.mean(), np.sqrt(dd.var(ddof=1) / len(dd) + dc.var(ddof=1) / len(dc))))
