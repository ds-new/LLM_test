#!/usr/bin/env python3
"""How much of a LoRA adapter survives being merged into bf16 weights (which already sit on the bf16 grid)?
Weight level : per LoRA layer, W0 (bf16), dW (float32, exact), kept = bf16(W0 + dW) - W0.
Logit level  : base, base+LoRA at run time (unmerged, as in training rollouts), merged -- all in bf16, same token ids.
Blind-safe: uses prompts and logits only; no scoring.
usage: merge_fidelity.py --base DIR --adapter DIR --prompts FILE.jsonl --out OUT.json [--device cuda:0] [--max-prompts 12] [--max-len 6000]"""
import argparse, json, math, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from peft.tuners.lora import LoraLayer

p = argparse.ArgumentParser()
p.add_argument('--base', required=True); p.add_argument('--adapter', required=True); p.add_argument('--prompts', required=True)
p.add_argument('--out', required=True); p.add_argument('--device', default='cuda:0'); p.add_argument('--max-prompts', type=int, default=12)
p.add_argument('--max-len', type=int, default=6000); p.add_argument('--name', default='default')
a = p.parse_args()
bf = torch.bfloat16
tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
rows = [json.loads(l) for l in open(a.prompts)][:a.max_prompts]
base = AutoModelForCausalLM.from_pretrained(a.base, dtype=bf, local_files_only=True).to(a.device)
pm = PeftModel.from_pretrained(base, a.adapter, local_files_only=True).eval()

# ---- weight level ----
tot = dict(n=0, changed=0, e_true=0.0, dot=0.0, e_err=0.0, layers=0)
per = []
with torch.no_grad():
    for name, mod in pm.named_modules():
        if not isinstance(mod, LoraLayer) or a.name not in mod.lora_A: continue
        w0 = mod.get_base_layer().weight.detach().float()
        dw = (mod.lora_B[a.name].weight.detach().float() @ mod.lora_A[a.name].weight.detach().float()) * float(mod.scaling[a.name])
        if dw.shape != w0.shape and dw.t().shape == w0.shape: dw = dw.t()   # Conv1D-style layers (fan_in_fan_out)
        kept = (w0 + dw).to(bf).float() - w0
        e_true = float((dw * dw).sum()); dot = float((kept * dw).sum()); e_err = float(((kept - dw) ** 2).sum())
        ch = int((kept != 0).sum()); n = kept.numel()
        tot['n'] += n; tot['changed'] += ch; tot['e_true'] += e_true; tot['dot'] += dot; tot['e_err'] += e_err; tot['layers'] += 1
        per.append(dict(name=name.split('base_model.model.')[-1], changed=ch / n, proj=dot / e_true if e_true else None,
                        rel_err=math.sqrt(e_err / e_true) if e_true else None,
                        dw_rms=math.sqrt(e_true / n), w0_rms=float(w0.pow(2).mean().sqrt())))
weight = dict(lora_layers=tot['layers'], elements=tot['n'], frac_elements_changed=tot['changed'] / max(tot['n'], 1),
              proj_kept_on_true=tot['dot'] / tot['e_true'] if tot['e_true'] else None,
              rel_err=math.sqrt(tot['e_err'] / tot['e_true']) if tot['e_true'] else None,
              dw_rms=math.sqrt(tot['e_true'] / max(tot['n'], 1)))
kinds = {}
for r in per:
    k = r['name'].split('.')[-1]; kinds.setdefault(k, []).append(r)
weight['by_kind'] = {k: dict(layers=len(v), changed=sum(x['changed'] for x in v) / len(v),
                             proj=sum(x['proj'] or 0 for x in v) / len(v), dw_rms=sum(x['dw_rms'] for x in v) / len(v),
                             w0_rms=sum(x['w0_rms'] for x in v) / len(v)) for k, v in sorted(kinds.items())}

# ---- logit level ----
def ids_of(r):
    x = tok(r['text'], add_special_tokens=False, return_tensors='pt')['input_ids'][:, -a.max_len:]
    return x.to(a.device)
def fwd(m, ids, n):   # keep only the last n positions (the answer span): full-vocabulary logits are large
    with torch.no_grad(): return m(ids).logits[0, -n:].float().cpu()
L = []
for r in rows:
    ids = ids_of(r); n_ans = int(r.get('answer_tokens', 0)) or ids.shape[1]
    n_ans = min(n_ans, ids.shape[1])
    l_lora = fwd(pm, ids, n_ans)
    with pm.disable_adapter(): l_base = fwd(pm, ids, n_ans)
    L.append((ids, n_ans, l_base, l_lora))
merged = pm.merge_and_unload()
logit = []
agg = dict(dd=0.0, dt=0.0, mm=0.0, kl_b=0.0, kl_m=0.0, pos=0, top_lm=0, top_lb=0, max_true=0.0, max_res=0.0)
for ids, n_ans, l_base, l_lora in L:
    b, lo, mg = l_base, l_lora, fwd(merged, ids, n_ans)
    dt, dm = lo - b, mg - b
    lp = torch.log_softmax(lo, -1); pb = torch.log_softmax(b, -1); pmg = torch.log_softmax(mg, -1)
    kl_b = float((lp.exp() * (lp - pb)).sum(-1).mean()); kl_m = float((lp.exp() * (lp - pmg)).sum(-1).mean())
    rec = dict(tokens=int(ids.shape[1]), span=int(b.shape[0]), proj=float((dm * dt).sum() / (dt * dt).sum()),
               cos=float((dm * dt).sum() / (dm.norm() * dt.norm() + 1e-30)), max_abs_true=float(dt.abs().max()),
               max_abs_resid=float((mg - lo).abs().max()), top1_lora_vs_merged=float((lo.argmax(-1) == mg.argmax(-1)).float().mean()),
               top1_lora_vs_base=float((lo.argmax(-1) == b.argmax(-1)).float().mean()), kl_lora_base=kl_b, kl_lora_merged=kl_m)
    logit.append(rec)
    agg['dd'] += float((dm * dt).sum()); agg['dt'] += float((dt * dt).sum()); agg['mm'] += float((dm * dm).sum())
    agg['kl_b'] += kl_b * b.shape[0]; agg['kl_m'] += kl_m * b.shape[0]; agg['pos'] += b.shape[0]
    agg['top_lm'] += float((lo.argmax(-1) == mg.argmax(-1)).sum()); agg['top_lb'] += float((lo.argmax(-1) == b.argmax(-1)).sum())
    agg['max_true'] = max(agg['max_true'], rec['max_abs_true']); agg['max_res'] = max(agg['max_res'], rec['max_abs_resid'])
summ = dict(prompts=len(L), positions=agg['pos'], proj_merged_on_true=agg['dd'] / agg['dt'] if agg['dt'] else None,
            cos=agg['dd'] / math.sqrt(agg['dt'] * agg['mm'] + 1e-30), max_abs_adapter_effect=agg['max_true'], max_abs_resid=agg['max_res'],
            top1_lora_vs_merged=agg['top_lm'] / max(agg['pos'], 1), top1_lora_vs_base=agg['top_lb'] / max(agg['pos'], 1),
            kl_lora_base=agg['kl_b'] / max(agg['pos'], 1), kl_lora_merged=agg['kl_m'] / max(agg['pos'], 1))
summ['kl_closed_by_merge'] = 1 - summ['kl_lora_merged'] / summ['kl_lora_base'] if summ['kl_lora_base'] else None
json.dump(dict(base=a.base, adapter=a.adapter, weight=weight, logit=summ, per_prompt=logit), open(a.out, 'w'), indent=1)
f = lambda x: 'None' if x is None else '%.4g' % x
print('WEIGHT layers=%d changed=%s proj=%s rel_err=%s dw_rms=%s' % (weight['lora_layers'], f(weight['frac_elements_changed']), f(weight['proj_kept_on_true']), f(weight['rel_err']), f(weight['dw_rms'])))
for k, v in weight['by_kind'].items(): print('  %-12s layers=%d changed=%s proj=%s dw_rms=%s w0_rms=%s' % (k, v['layers'], f(v['changed']), f(v['proj']), f(v['dw_rms']), f(v['w0_rms'])))
print('LOGIT prompts=%d positions=%d proj=%s cos=%s max_effect=%s max_resid=%s top1(lora=merged)=%s top1(lora=base)=%s KL(lora||base)=%s KL(lora||merged)=%s closed=%s' % (
    summ['prompts'], summ['positions'], f(summ['proj_merged_on_true']), f(summ['cos']), f(summ['max_abs_adapter_effect']), f(summ['max_abs_resid']),
    f(summ['top1_lora_vs_merged']), f(summ['top1_lora_vs_base']), f(summ['kl_lora_base']), f(summ['kl_lora_merged']), f(summ['kl_closed_by_merge'])))
