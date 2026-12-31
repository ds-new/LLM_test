"""SFT warm start; LoRA r64/a128 all-linear; seq = gen-prompt+answer+im_end, loss on answer+im_end."""
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import torch, torch.distributed as dist, torch.nn.functional as F
p = argparse.ArgumentParser(); A = p.add_argument
A('--model', required=True); A('--data', required=True); A('--out', required=True)
for k, v in dict(max_len=6400, max_tokens_per_batch=16384, grad_accum=4, lr=1e-4, warmup=0.03, epochs=1, seed=42,
                val_frac=0.02, log_steps=5, save_steps=100).items(): A('--'+k.replace('_', '-'), type=type(v), default=v)
A('--resume', default='')  # auto|<ckpt>
A('--attn', default='flash_attention_2'); A('--no-bf16', action='store_true'); A('--no-grad-ckpt', action='store_true')
A('--end-token', default='<|im_end|>'); A('--wandb-project', default='')
a = p.parse_args()
E = os.environ; WS, RK, LRK = int(E.get('WORLD_SIZE', 1)), int(E.get('RANK', 0)), int(E.get('LOCAL_RANK', 0))
cuda = torch.cuda.is_available()
if WS > 1: dist.init_process_group('nccl' if cuda else 'gloo')
dev = torch.device(f'cuda:{LRK}' if cuda else 'cpu')
if cuda: torch.cuda.set_device(dev)
log = lambda *x: RK == 0 and print(*x, flush=True)
def allsum(v):
    t = torch.tensor(v, dtype=torch.float64, device=dev)
    if WS > 1: dist.all_reduce(t)
    return t.tolist()
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
random.seed(a.seed); torch.manual_seed(a.seed)
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
END = tok.convert_tokens_to_ids(a.end_token)
assert isinstance(END, int) and END != tok.unk_token_id, 'end token'
gc = Path(a.model)/'generation_config.json'
if gc.exists():
    eos = json.loads(gc.read_text()).get('eos_token_id'); eos = eos if isinstance(eos, list) else [eos]
    assert END in eos, f'{END} not in generation_config eos {eos}'
enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
ex, mism = [], 0
for i, line in enumerate(open(a.data, encoding='utf-8')):
    if not line.strip(): continue
    m = json.loads(line)['messages']
    assert [x['role'] for x in m] == ['system', 'user', 'assistant'], f'line {i}: roles'
    pid = enc(tok.apply_chat_template(m[:2], tokenize=False, add_generation_prompt=True))
    ids = pid + enc(m[2]['content']) + [END]
    if len(ids) > a.max_len: sys.exit(f'line {i}: {len(ids)} tokens > --max-len (no truncation)')
    mism += enc(tok.apply_chat_template(m, tokenize=False))[:len(ids)] != ids
    ex.append((ids, len(pid)))
log(f'n={len(ex)} tpl_mismatch={mism} loss_span#0={tok.decode(ex[0][0][ex[0][1]:])!r}')
o = list(range(len(ex))); random.Random(a.seed).shuffle(o)
nv = max(1, int(len(ex)*a.val_frac)) if a.val_frac > 0 else 0
val, tr = [ex[i] for i in o[:nv]], [ex[i] for i in o[nv:]]
def buckets(data):
    bs, cur = [], []
    for e in sorted(data, key=lambda e: len(e[0])):
        if cur and (len(cur)+1)*len(e[0]) > a.max_tokens_per_batch: bs.append(cur); cur = []
        cur.append(e)
    return bs + ([cur] if cur else [])
def shard(bs, ep):
    bs = list(bs); random.Random(a.seed*1000+ep).shuffle(bs)
    bs += bs[:(-len(bs)) % WS]  # equal count per rank
    return bs[RK::WS]
def collate(b):
    L = max(len(x) for x, _ in b); pad = END if tok.pad_token_id is None else tok.pad_token_id
    ids = torch.full((len(b), L), pad); am = torch.zeros_like(ids); lab = torch.full_like(ids, -100)
    for j, (x, s) in enumerate(b):
        ids[j, :len(x)] = torch.tensor(x); am[j, :len(x)] = 1; lab[j, s:len(x)] = ids[j, s:len(x)]
    return ids.to(dev), am.to(dev), lab.to(dev)
TB, VB = buckets(tr), buckets(val)
spe = math.ceil(len(shard(TB, 0))/a.grad_accum); total = spe*a.epochs
attn = a.attn
if attn == 'flash_attention_2':
    try: import flash_attn  # noqa
    except Exception as e: attn = 'sdpa'; log('no flash_attn -> sdpa:', e)
dt = torch.float32 if a.no_bf16 else torch.bfloat16
base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, attn_implementation=attn, local_files_only=True)
base.config.use_cache = False
if not a.no_grad_ckpt:
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); base.enable_input_require_grads()
model = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, target_modules='all-linear', lora_dropout=0.0,
                                        bias='none', task_type='CAUSAL_LM')).to(dev)
class Loss(torch.nn.Module):  # lm_head on answer positions only
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, ids, am, lab):
        c = s.m.base_model.model
        h = c.model(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
        t = lab[:, 1:]; k = t != -100
        return F.cross_entropy(c.lm_head(h[k]).float(), t[k], reduction='sum')
net = core = Loss(model)
if WS > 1: net = torch.nn.parallel.DistributedDataParallel(core, [LRK] if cuda else None, broadcast_buffers=False)
params = [q for q in model.parameters() if q.requires_grad]
log(f'attn={attn} {dt} lora={sum(q.numel() for q in params)/1e6:.1f}M batches={len(TB)}/{len(VB)} steps={total} ws={WS}')
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0)
sch = get_cosine_schedule_with_warmup(opt, math.ceil(a.warmup*total), total)
ckpts = lambda: sorted(out.glob('ckpt-*'), key=lambda x: int(x.name[5:]))
step = 0; ck = ckpts() if a.resume == 'auto' else [Path(a.resume)] if a.resume else []
if ck:
    c = ck[-1]; set_peft_model_state_dict(model, load_file(str(c/'adapter_model.safetensors')))
    st = torch.load(c/'trainer_state.pt', map_location='cpu', weights_only=False)
    opt.load_state_dict(st['opt']); sch.load_state_dict(st['sch']); step = st['step']; log('resumed', c)
def save(tag, state=True):
    if RK == 0:
        d = out/tag; model.save_pretrained(d, safe_serialization=True)
        if state:
            torch.save({'opt': opt.state_dict(), 'sch': sch.state_dict(), 'step': step}, d/'trainer_state.pt')
            for x in ckpts()[:-2]: shutil.rmtree(x)  # keep last 2
    if WS > 1: dist.barrier()
@torch.no_grad()
def evaluate():  # no DDP: uneven
    core.eval(); s = n = 0.
    for b in VB[RK::WS]:
        ids, am, lab = collate(b); s += core(ids, am, lab).item(); n += (lab[:, 1:] != -100).sum().item()
    core.train(); s, n = allsum([s, n]); return s/max(n, 1)
wb = None
if a.wandb_project and RK == 0:
    E['WANDB_MODE'] = 'offline'
    try: import wandb; wb = wandb.init(project=a.wandb_project, dir=str(out), config=vars(a))
    except Exception as e: log('no wandb:', e)
mf = open(out/'metrics.jsonl', 'a') if RK == 0 else None
def emit(r):
    if RK: return
    log(json.dumps(r)); mf.write(json.dumps(r)+'\n'); mf.flush()
    if wb: wb.log(r, step=r['step'])
t0 = tw = time.time(); toks = 0; last = float('nan'); net.train()
for ep in range(a.epochs):
    bs = shard(TB, ep)
    for k in range(spe):
        if ep*spe+k < step: continue  # resume
        grp = bs[k*a.grad_accum:(k+1)*a.grad_accum]
        ntgt = allsum(sum(len(x)-s for b in grp for x, s in b))
        ls = 0.
        for j, b in enumerate(grp):
            ids, am, lab = collate(b); toks += int(am.sum())
            with net.no_sync() if WS > 1 and j < len(grp)-1 else torch.enable_grad():
                l = net(ids, am, lab); (l*WS/ntgt).backward(); ls += l.item()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1; last = allsum(ls)/ntgt
        if step % a.log_steps == 0 or step == total:
            tps = allsum(toks)/(time.time()-tw); tw = time.time(); toks = 0
            emit(dict(step=step, ep=ep, loss=last, lr=sch.get_last_lr()[0], gnorm=gn, tok_s=tps, sec=time.time()-t0))
        if step % a.save_steps == 0 and step < total:
            save(f'ckpt-{step}'); emit(dict(step=step, val_loss=evaluate()))
vl = evaluate() if VB else float('nan'); save('adapter', False)
if RK == 0:
    f = out/'adapter'/'adapter_model.safetensors'; h = open(f, 'rb'); n = int.from_bytes(h.read(8), 'little')
    nt = len(set(json.loads(h.read(n))) - {'__metadata__'})
    nzB = sum(int(v.abs().sum() > 0) for kk, v in load_file(str(f)).items() if 'lora_B' in kk)
    import transformers as T, peft
    S = dict(steps=step, final_train_loss=last, final_val_loss=vl, elapsed_s=time.time()-t0,
             n_train=len(tr), n_val=len(val), world_size=WS, attn=attn, args=vars(a),
             data_sha256=sha(a.data), script_sha256=sha(__file__), template_mismatch=mism,
             versions={'python': sys.version.split()[0], **{x.__name__: x.__version__ for x in (torch, T, peft)}},
             selfcheck=dict(tensors=nt, lora_B_nonzero=nzB, ok=nt > 0 and nzB > 0))
    (out/'sft_summary.json').write_text(json.dumps(S, indent=2)); emit(dict(step=step, val_loss=vl))
    log('SELFCHECK', 'PASS' if S['selfcheck']['ok'] else 'FAIL', S['selfcheck'])
    if wb: wb.finish()
    if not S['selfcheck']['ok']: sys.exit(2)
if WS > 1: dist.destroy_process_group()
