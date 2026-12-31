# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_0640_qkpair.py (sha256 b10fb09fb82e2d53).
# Changed lines: the checkpoint path literal wrapped by the path map; the rises also printed per 1000 steps (00:55 item 1); every other line is the source's.
# >>> checkpoint path map (mk_anneal.py)
# Steps <= 22889 are stage 1 (runs/a800x2_s1), later steps the anneal (runs/a800x2_anneal, same model config and
# checkpoint format); '%' on the wrapped path literal picks the directory by the step it formats.
class _CkptPath(str):
    def __mod__(self, arg):
        path = str.__mod__(self, arg)
        step = int(arg[0] if isinstance(arg, tuple) else arg)
        if step <= 22889:
            return path
        assert path.count('/runs/a800x2_s1/') == 1, path
        return path.replace('/runs/a800x2_s1/', '/runs/a800x2_anneal/')
# <<< checkpoint path map
import torch, sys
# 2026-12-29 06:40 check: the QK gain components watched in the 02:35 projections (L23 19/51, L11 18/50, L03 17/49, L07
# 18/50; check_0600_qkall.py lists only components that rose > 5% twice) at the steps given, with their share of the layer's
# bound, plus each attention layer's three largest components at the last step. Same components as check_0600_qkall.py
# (rotary pairs i/i+32 as max(1+wq)*max(1+wk), non-rotary channels as (1+wq)*(1+wk)). Read-only (norm weights only).
# Usage: python3 check_0640_qkpair.py 17000 18000 19000
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
STEPS = [int(x) for x in sys.argv[1:]]
ROT = 64; HALF = ROT // 2
WATCH = {23: 19, 11: 18, 3: 17, 7: 18}
name = lambda i: ('pair %d/%d' % (i, i + HALF)) if i < HALF else ('ch %d' % (ROT + i - HALF))
val = {}
for s in STEPS:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in (3, 7, 11, 15, 19, 23):
        q = 1 + sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = 1 + sd['blocks.%d.mixer.k_norm.weight' % l].float()
        pr = torch.maximum(q[:HALF], q[HALF:ROT]) * torch.maximum(k[:HALF], k[HALF:ROT])
        val[(s, l)] = torch.cat([pr, q[ROT:] * k[ROT:]]).numpy()
    del sd
for l, i in WATCH.items():
    v = [val[(s, l)][i] for s in STEPS]
    print('L%02d %s: %s | rises %s | share of the layer bound %s | bound component at %d: %s' % (
        l, name(i), ' -> '.join('%.3f' % x for x in v), ', '.join('%+.1f%% (%+.1f%% per 1000 steps)' % (100 * (b / a - 1), 100 * (b / a - 1) * 1000 / (t - u)) for a, b, u, t in zip(v, v[1:], STEPS, STEPS[1:])),
        ', '.join('%.2f' % (val[(s, l)][i] / val[(s, l)].max()) for s in STEPS), STEPS[-1], name(int(val[(STEPS[-1], l)].argmax()))), flush=True)
for l in (3, 7, 11, 15, 19, 23):
    v = val[(STEPS[-1], l)]
    top = sorted(range(len(v)), key=lambda i: -v[i])[:3]
    print('L%02d at %d: bound %.3f; largest %s' % (l, STEPS[-1], v.max(), ', '.join('%s %.3f' % (name(i), v[i]) for i in top)), flush=True)
