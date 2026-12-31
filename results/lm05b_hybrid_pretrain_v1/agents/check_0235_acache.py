import json, os, shutil, hashlib, torch
# 2026-12-29 02:35 check: the step-19000 save (about 06:35) deletes step_00016000 (keep_last 3, keep_every 5000), so its
# GDN A = exp(A_log) and softplus(dt_bias) for every layer are cached here in the layout of a_cache_1010.json
# ({step: {layer: {'A': [16], 'softplus_dt_bias': [16]}}}), for rule (ii) of check_*_heads.py at 19000 (A at four checkpoints
# 1000 steps apart: 16000 from this cache, 17000/18000/19000 from the checkpoints), and its meta.json (data cursors) is copied
# for the re-read split. Read-only on the checkpoint; writes a_cache_0235.json and meta_cache/step_00016000.meta.json.
D = '/root/autodl-tmp/lm05b_agents/'
S = 16000
P = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/' % S
sd = torch.load(P + 'model.pt', map_location='cpu', weights_only=True, mmap=True)
out = {str(S): {}}
for l in range(24):
    k = 'blocks.%d.mixer.A_log' % l
    if k in sd:
        out[str(S)][str(l)] = {'A': sd[k].float().exp().tolist(),
                               'softplus_dt_bias': torch.nn.functional.softplus(sd['blocks.%d.mixer.dt_bias' % l].float()).tolist()}
del sd
tmp = D + 'a_cache_0235.json.tmp'
json.dump(out, open(tmp, 'w'))
os.replace(tmp, D + 'a_cache_0235.json')
os.makedirs(D + 'meta_cache', exist_ok=True)
shutil.copy2(P + 'meta.json', D + 'meta_cache/step_%08d.meta.json' % S)
h = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
L = sorted(int(x) for x in out[str(S)])
print('cached step %d: %d GDN layers %s; L0 A %s' % (S, len(L), L, [round(x, 1) for x in out[str(S)]['0']['A']]))
print('largest A outside layer 0:', sorted(((round(v, 1), l, i) for l in L if l > 0 for i, v in enumerate(out[str(S)][str(l)]['A'])), reverse=True)[:2])
print('meta.json copied, sha %s = %s' % (h(P + 'meta.json'), h(D + 'meta_cache/step_%08d.meta.json' % S)))
