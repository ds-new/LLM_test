import sys, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.gdn as G
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
FL = -float(cfg.gdn_g_floor) + 1e-4
SEP = int(cfg.sep_token_id); NW = 4; CH, PAIR = 41, 9
ST = {'layer': None}; REC = {}
orig_core = G.gdn_core
def core(q, k, v, g, beta, scale, backend=None):
    if ST['layer'] is not None:
        REC.setdefault(ST['layer'], []).append((g <= FL).float().mean(dim=(0, 1)))
    return orig_core(q, k, v, g, beta, scale, backend)
G.gdn_core = core
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append((name, w, torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1)))
print('%d sequences (%d windows x 1024 tokens per domain), separators %d' % (len(seqs), NW, sum(int((x == SEP).sum()) for _, _, x in seqs)), flush=True)
for step in [int(s) for s in sys.argv[1:]]:
    m = LM(cfg)
    m.load_state_dict(torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    gdn = []
    for i, blk in enumerate(m.blocks):
        if blk.mixer.__class__.__name__ == 'GatedDeltaNet':
            gdn.append(i)
            blk.mixer.register_forward_pre_hook(lambda mod, inp, i=i: ST.__setitem__('layer', i))
            blk.mixer.register_forward_hook(lambda mod, inp, out: ST.__setitem__('layer', None))
    KC, QC = [], []
    m.blocks[19].mixer.k_norm.register_forward_hook(lambda mod, inp, out: KC.append(out.detach().float()))
    m.blocks[19].mixer.q_norm.register_forward_hook(lambda mod, inp, out: QC.append(out.detach().float()))
    REC.clear(); es, en, qs = [], [], []
    for name, w, x in seqs:
        KC.clear(); QC.clear()
        with torch.no_grad():
            m(x)
        e = KC[0][0].pow(2)
        e = e / e.sum(-1, keepdim=True)
        sep = (x[0] == SEP)
        if sep.any():
            es.append(e[sep].reshape(-1, e.shape[-1]))
        en.append(e[~sep].reshape(-1, e.shape[-1]))
        eq = QC[0][0].pow(2); qs.append((eq / eq.sum(-1, keepdim=True)).reshape(-1, eq.shape[-1]))
    fs = {l: torch.stack(REC[l]).mean(0) for l in gdn}
    print(step, 'layer-0 floored share per head on these sequences:', [round(float(v), 3) for v in fs[0]], flush=True)
    worst = max(((float(fs[l].max()), l, int(fs[l].argmax())) for l in gdn if l != 0))
    print(step, 'outside layer 0: max floored share %.5f (layer %d head %d); layers with any floored token: %s' % (worst[0], worst[1], worst[2], [l for l in gdn if l != 0 and float(fs[l].max()) > 0]), flush=True)
    ES = torch.cat(es).mean(0); EN = torch.cat(en).mean(0); EQ = torch.cat(qs).mean(0)
    rk = int((ES > ES[CH]).sum()) + 1
    print(step, 'L19 k energy share, separator positions: ch%d %.4f, pair (%d,%d) %.4f, rank of ch%d %d of %d, top5 %s' % (CH, ES[CH], PAIR, CH, ES[CH] + ES[PAIR], CH, rk, ES.numel(), torch.topk(ES, 5).indices.tolist()), flush=True)
    print(step, 'L19 k energy share, other positions: ch%d %.4f, pair %.4f | uniform would be %.4f | q (all positions): ch%d %.4f, pair %.4f, top5 %s' % (CH, EN[CH], EN[CH] + EN[PAIR], 1.0 / ES.numel(), CH, EQ[CH], EQ[CH] + EQ[PAIR], torch.topk(EQ, 5).indices.tolist()), flush=True)
    del m
