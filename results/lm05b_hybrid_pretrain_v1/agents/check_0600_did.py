import json, numpy as np
A = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_2155.json'))
B = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_0200.json'))
C = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_0600.json'))
print('same 64 documents:', A['sel_dup'] == C['sel_dup'] and A['sel_clean'] == C['sel_clean'] and B['sel_dup'] == C['sel_dup'] and B['sel_clean'] == C['sel_clean'])
r11, r12, r13 = A['res']['11000'], B['res']['12000'], C['res']['13000']
for s, r in (('11000', r11), ('12000', r12), ('13000', r13)):
    print(s, 'duplicated %.4f clean %.4f | gap token-weighted %.4f | gap per-doc mean %.4f' % (r['dup']['nll_per_token'], r['clean']['nll_per_token'], r['dup']['nll_per_token'] - r['clean']['nll_per_token'], np.mean(r['dup']['per_doc']) - np.mean(r['clean']['per_doc'])))
for lab, a, b in (('11000 -> 13000', r11, r13), ('12000 -> 13000', r12, r13)):
    dd = np.array(b['dup']['per_doc']) - np.array(a['dup']['per_doc']); dc = np.array(b['clean']['per_doc']) - np.array(a['clean']['per_doc'])
    print('per-doc NLL change %s: duplicated %.4f (se %.4f), clean %.4f (se %.4f), difference-in-differences %.4f (se %.4f)' % (lab, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), dc.mean(), dc.std(ddof=1) / np.sqrt(len(dc)), dd.mean() - dc.mean(), np.sqrt(dd.var(ddof=1) / len(dd) + dc.var(ddof=1) / len(dc))))
