import json, numpy as np
# Duplicate-document DiD at 14000 for the same 64 English val documents (11000 from dupnll_2155.json, 13000 from dupnll_0600.json).
A = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_2155.json'))
C = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_0600.json'))
D = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_1010.json'))
print('same 64 documents:', A['sel_dup'] == D['sel_dup'] and A['sel_clean'] == D['sel_clean'] and C['sel_dup'] == D['sel_dup'] and C['sel_clean'] == D['sel_clean'])
r11, r13, r14 = A['res']['11000'], C['res']['13000'], D['res']['14000']
for s, r in (('11000', r11), ('13000', r13), ('14000', r14)):
    print(s, 'duplicated %.4f clean %.4f | gap token-weighted %.4f | gap per-doc mean %.4f' % (r['dup']['nll_per_token'], r['clean']['nll_per_token'], r['dup']['nll_per_token'] - r['clean']['nll_per_token'], np.mean(r['dup']['per_doc']) - np.mean(r['clean']['per_doc'])))
for lab, a, b in (('11000 -> 14000', r11, r14), ('13000 -> 14000', r13, r14)):
    dd = np.array(b['dup']['per_doc']) - np.array(a['dup']['per_doc']); dc = np.array(b['clean']['per_doc']) - np.array(a['clean']['per_doc'])
    print('per-doc NLL change %s: duplicated %.4f (se %.4f), clean %.4f (se %.4f), difference-in-differences %.4f (se %.4f)' % (lab, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), dc.mean(), dc.std(ddof=1) / np.sqrt(len(dc)), dd.mean() - dc.mean(), np.sqrt(dd.var(ddof=1) / len(dd) + dc.var(ddof=1) / len(dc))))
