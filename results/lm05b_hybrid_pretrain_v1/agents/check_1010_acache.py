import json, torch
# Cache A = exp(A_log) and softplus(dt_bias) of every GDN layer at the checkpoints that the 15000 save will thin out
# (12000 is deleted then), so the 15000 heads check can use 1000-step-spaced checkpoints 12000/13000/14000/15000.
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
out = {}
for s in (10000, 12000, 13000, 14000):
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    r = {}
    for l in range(24):
        k = 'blocks.%d.mixer.A_log' % l
        if k in sd:
            r[str(l)] = {'A': sd[k].float().exp().tolist(), 'softplus_dt_bias': torch.nn.functional.softplus(sd['blocks.%d.mixer.dt_bias' % l].float()).tolist()}
    out[str(s)] = r
    del sd
json.dump(out, open('/root/autodl-tmp/lm05b_agents/a_cache_1010.json', 'w'))
print('cached steps', list(out), '| layers per step', [len(v) for v in out.values()], '| L4 h7 A', [round(out[s]['4']['A'][7], 2) for s in out])
