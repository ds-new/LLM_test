"""Gradient simulation (method of arXiv 2612.24033), adapted to the recipe used here. Published version: full fine-tuning with plain SGD and Dr. GRPO
advantages; the simulated update then equals the training update on a frozen kernel. Here training uses LoRA, AdamW and std-normalised GRPO, so:
  * gradients are taken with respect to the LoRA B matrices (at the start B = 0, hence the gradient of A is exactly zero);
  * advantages follow normalised GRPO in expectation over a group of eight (group_scale below);
  * two kernels are computed: "gradient_simulation" (plain inner product, as published) and "gradient_simulation_adam" (inner product after dividing each
    coordinate by the root of its second moment, the diagonal rescaling that AdamW applies);
  * one unknown step size per kernel is fitted to one number: the gain in correct answers of the pilot run, which is rewarded by the COMPLETE check
    with a seed outside the registered ones. No run rewarded by the simplified check is used.
Stages: bank (choose completions) -> grads (GPU, sharded) -> gram -> predict."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import tasks
from .decide import cut
from .families import GROUPS
from .settings import TRAIN, VARIANTS, WORK

BUCKETS, PER_CLASS = 2048, 3


# ---------------------------------------------------------------- bank
def choose_bank(rows, limit=10**9, seed=0, per_class=PER_CLASS, work='six'):
    """per task up to three completions of each kind (accepted or not by each check), with weights that restore the sampling frequencies; a reply
    beyond the training limit is cut there and holds no answer, as in training"""
    out = []
    for g, r in enumerate(rows):
        t = tasks.make('audit', r['family'], r['index']); rng = np.random.default_rng([seed, g]); kinds = {}
        for a in r['answers']:
            j = tasks.judge(cut(a, limit), t); kinds.setdefault((j['lo'], j['hi']), []).append(a)
        for (lo, hi), A in sorted(kinds.items()):
            for i in sorted(rng.permutation(len(A))[:per_class]):
                out.append(dict(group=g, family=r['family'], index=r['index'], lo=lo, hi=hi, weight=len(A) / min(len(A), per_class) / len(r['answers']), text=A[i]['text'], finish=A[i]['finish'], end=A[i].get('end'), limit=limit, work=work))
    return out


# ---------------------------------------------------------------- gradients (torch, transformers and peft are imported only here)
def load_model(path, device, dtype='bfloat16', seed=0):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype), attn_implementation='sdpa'); m.config.use_cache = False; m.to(device); torch.manual_seed(seed)
    m = get_peft_model(m, LoraConfig(r=TRAIN['lora_rank'], lora_alpha=TRAIN['lora_alpha'], target_modules='all-linear', lora_dropout=0.0, bias='none', task_type='CAUSAL_LM')); m.eval()
    B = {n: p for n, p in m.named_parameters() if '.lora_B.' in n}
    for n, p in m.named_parameters(): p.requires_grad_(n in B)
    if not B or any(bool(p.detach().any()) for p in B.values()): raise SystemExit('LoRA B is not zero at the start')
    return m, B


def encode(tok, row):
    P = tok.apply_chat_template([dict(role='user', content=tasks.prompt(tasks.make('audit', row['family'], row['index']), row['work']))], add_generation_prompt=True, tokenize=True)
    C = tok(row['text'], add_special_tokens=False)['input_ids'] + ([row['end']] if row['finish'] == 'stop' else [])          # the token that ended this reply
    return P, C[:row['limit']]


def backward(model, P, C, device):
    """gradient of the full-completion log-likelihood, left in B.grad"""
    import torch
    ids = torch.tensor([P + C], device=device); logits = model(input_ids=ids, logits_to_keep=len(C) + 1).logits[0, :-1].float()
    lp = -torch.nn.functional.cross_entropy(logits, ids[0, len(P):], reduction='sum'); model.zero_grad(set_to_none=True); lp.backward(); return float(lp.detach())


class Sketch:
    """CountSketch with 2,048 buckets per transformer layer"""
    def __init__(self, B, device, buckets=BUCKETS):
        import re, torch, zlib
        layer = {n: int(re.search(r'\.layers\.(\d+)\.', n).group(1)) for n in B}; self.k, self.dim, self.maps = buckets, (max(layer.values()) + 1) * buckets, {}
        for n, p in B.items():
            g = torch.Generator(device=device).manual_seed(zlib.crc32(n.encode()))
            self.maps[n] = (torch.randint(0, buckets, (p.numel(),), generator=g, device=device) + layer[n] * buckets, torch.randint(0, 2, (p.numel(),), generator=g, device=device, dtype=torch.int8) * 2 - 1)

    def __call__(self, B, scale=None):
        import torch
        out = torch.zeros(self.dim, device=next(iter(B.values())).device)
        for n, p in B.items():
            i, s = self.maps[n]; g = p.grad.detach().float().reshape(-1); out.scatter_add_(0, i, s * (g if scale is None else g * scale[n])); 
        return out


def second_moment(model, B, enc, weights, device):
    """weighted mean of the squared per-completion gradient, coordinate by coordinate -> factor v^(-1/4), so that the inner product carries 1/sqrt(v)"""
    import torch
    v = {n: torch.zeros(p.numel(), device=device) for n, p in B.items()}; tot = 0.
    for (P, C), w in zip(enc, weights):
        backward(model, P, C, device); tot += w
        for n, p in B.items(): v[n] += w * p.grad.detach().float().reshape(-1) ** 2
    mean = sum(float(x.sum()) for x in v.values()) / tot / sum(x.numel() for x in v.values())
    return {n: (x / tot + 1e-6 * mean) ** -.25 for n, x in v.items()}


def grads(model_path, bank, shard, out, device='cuda', dtype='bfloat16', moment_rows=400, buckets=BUCKETS):
    import torch
    from transformers import AutoTokenizer
    i, k = shard; tok = AutoTokenizer.from_pretrained(model_path); model, B = load_model(model_path, device, dtype); sk = Sketch(B, device, buckets)
    enc = [encode(tok, r) for r in bank]; pick = np.random.default_rng(1).permutation(len(bank))[:moment_rows]          # the same rows in every shard
    scale = second_moment(model, B, [enc[j] for j in pick], [bank[j]['weight'] for j in pick], device); mine = range(i, len(bank), k); Z = np.zeros((2, len(mine), sk.dim), np.float32)
    for a, j in enumerate(mine):
        backward(model, *enc[j], device); z = torch.stack([sk(B), sk(B, scale)])
        if not torch.isfinite(z).all(): raise SystemExit(f'non-finite gradient in bank row {j}')
        Z[:, a] = z.cpu().numpy()
    np.save(out, Z)


def gram(files, n, device='cuda'):
    import torch
    k = len(files); parts = [np.load(f) for f in files]; Z = np.zeros((2, n, parts[0].shape[2]), np.float32)
    for i, p in enumerate(parts): Z[:, i::k] = p
    K = []
    for z in Z: t = torch.from_numpy(z).to(device); K.append((t @ t.T).cpu().numpy())
    return np.stack(K)


# ---------------------------------------------------------------- simulation (numpy)
def group_scale(q, G=TRAIN['answers']):
    """E over the number k of accepted answers in a group of G of k(G-k)/G^2 / std, the factor in front of (mean feature of accepted - mean feature of
    rejected) in the normalised GRPO gradient; std is the unbiased one, as in verl"""
    q = np.clip(np.asarray(q, float), 0, 1); k = np.arange(1, G); return (np.array([math.comb(G, j) for j in k]) * q[..., None] ** k * (1 - q[..., None]) ** (G - k) * np.sqrt(k * (G - k) * (G - 1) / G ** 3)).sum(-1)


def simulate(K, group, weight, reward, eta, steps, read=()):
    """policy over the bank: p_i proportional to weight_i exp(u_i) within a task; one expected GRPO step per iteration over all tasks. -> {step: p}"""
    n = group.max() + 1; u, r, keep = np.zeros(len(group)), reward.astype(float), {}

    def policy():
        m = np.full(n, -np.inf); np.maximum.at(m, group, u); p = weight * np.exp(u - m[group]); return p / np.bincount(group, p, n)[group]
    for s in range(steps + 1):
        p = policy()
        if s in read: keep[s] = p
        if s == steps: break
        q = np.clip(np.bincount(group, p * r, n), 0, 1); c = group_scale(q); live = (q > 1e-12) & (q < 1 - 1e-12); qi = np.where(live, q, .5)
        u = u + eta * (K @ ((np.where(live, c, 0.)[group] * (p * r / qi[group] - p * (1 - r) / (1 - qi[group])) / n).astype(K.dtype)))
    return keep


def calibrate(K, group, weight, hi, target, steps):
    """step size at which the simulated complete-check run gains `target` correct answers after `steps` steps (smallest such step size on a log grid,
    refined by bisection); when no step size reaches it, the one with the largest gain"""
    n = group.max() + 1; g = lambda e: float((simulate(K, group, weight, hi, e, steps, (steps,))[steps] * hi).sum() / n - (weight * hi).sum() / n)
    base = 1 / float(np.mean(np.diag(K))); grid = base * 10. ** np.arange(-3, 4.01, .5); G = [g(e) for e in grid]
    j = next((i for i, x in enumerate(G) if x >= target), None)
    if j is None: b = int(np.argmax(G)); return dict(eta=float(grid[b]), gain=G[b], reached=False)
    if j == 0: return dict(eta=float(grid[0]), gain=G[0], reached=True)
    a, b = math.log(grid[j - 1]), math.log(grid[j])
    for _ in range(20):
        m = (a + b) / 2; a, b = (a, m) if g(math.exp(m)) >= target else (m, b)
    return dict(eta=math.exp(b), gain=g(math.exp(b)), reached=True)


def predict(K, bank, target, pilot_steps, steps):
    """steps: the evaluated ones -> {family|variant: predicted D, mean over the steps}, {family|variant: {step: predicted D}} and the calibration, for one kernel"""
    group, weight, lo, hi = (np.array([r[k] for r in bank]) for k in ('group', 'weight', 'lo', 'hi')); cell = np.array([f"{r['family']}|{tasks.variant(r['family'], r['index'])}" for r in bank]); ex = lo & ~hi
    cal = calibrate(K, group, weight, hi, target, pilot_steps); P = {a: simulate(K, group, weight, r, cal['eta'], max(steps), steps) for a, r in (('lo', lo), ('hi', hi))}
    by = {}
    for c in (f'{f}|{v}' for f in GROUPS['train'] for v in VARIANTS):
        m = cell == c; k = len(set(group[m])); by[c] = {t: float((P['lo'][t][m] * ex[m]).sum() / k - (P['hi'][t][m] * ex[m]).sum() / k) for t in steps}
    return {c: float(np.mean(list(v.values()))) for c, v in by.items()}, by, cal


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['bank', 'grads', 'gram']); ap.add_argument('--audit'); ap.add_argument('--dir', required=True); ap.add_argument('--model')
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=1024); ap.add_argument('--work', choices=list(WORK)); a = ap.parse_args(); d = Path(a.dir); d.mkdir(parents=True, exist_ok=True); i, k = map(int, a.shard.split('/'))
    if a.stage == 'bank':
        b = choose_bank([json.loads(x) for x in Path(a.audit).read_text().splitlines()], a.limit, work=a.work or ap.error('--work is needed')); (d / 'bank.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in b)); print(len(b), 'completions'); return
    bank = [json.loads(x) for x in (d / 'bank.jsonl').read_text().splitlines()]
    if a.stage == 'grads': grads(a.model, bank, (i, k), d / f'Z{i}of{k}.npy')
    else:
        f = sorted(d.glob('Z*of*.npy')); k = int(f[0].stem.split('of')[1]); f = [d / f'Z{j}of{k}.npy' for j in range(k)]; np.save(d / 'gram.npy', gram(f, len(bank))); [x.unlink() for x in f]; print('gram', len(bank))


if __name__ == '__main__': main()
