"""Does the evaluation use the trained model? Smoke test of every model: vLLM answers one development task of each training family with an adapter that it loads
from a file, as in every evaluation, and records the probability of each token; transformers + peft then compute the probabilities of the same tokens with the
adapter and, for contrast, without it and without one kind of its modules at a time (all q_proj, ...). The mean absolute difference must be small with the whole
adapter, clearly larger without it, and larger without any kind of module: an engine that drops a part of the adapter in silence would fail. No answer is scored.
usage: python -m apx.agree sample  --model PATH --adapter DIR --work six --out TOKENS
       python -m apx.agree compare --model PATH --adapter DIR --tokens TOKENS --out RESULT"""
import argparse
import json
import math
from pathlib import Path

from . import sample, tasks
from .families import GROUPS
from .settings import RULES, WORK

NEAR, FACTOR = .02, 2.          # largest mean difference with the adapter; without it the difference must be at least FACTOR times as large


def with_vllm(model, adapter, work, limit=RULES['response'], seed=3):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    llm = sample.engine(model, limit, seed, True); tok = llm.get_tokenizer(); T = [tasks.make('dev', f, 0) for f in GROUPS['train']]
    P = [tok.apply_chat_template([dict(role='user', content=tasks.prompt(t, work))], add_generation_prompt=True, tokenize=True) for t in T]
    S = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=limit, seed=sample.request_seed(seed, t), logprobs=0) for t in T]; out = []
    for p, r in zip(P, llm.generate([dict(prompt_token_ids=p) for p in P], S, use_tqdm=False, lora_request=LoRARequest('trained', 1, str(Path(adapter).resolve()))), strict=True):
        o = r.outputs[0]; out.append(dict(prompt=list(p), reply=list(o.token_ids), p=[math.exp(d[t].logprob) for t, d in zip(o.token_ids, o.logprobs, strict=True)]))
    return out


def with_peft(model, adapter, rows, device='cuda', dtype='bfloat16'):
    """-> mean absolute difference of the token probabilities to those in rows: with the adapter, without it, and without each kind of module"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype), attn_implementation='sdpa').to(device), str(adapter)); m.eval(); L = {}
    for name, x in m.named_modules():
        if isinstance(getattr(x, 'scaling', None), dict) and x.scaling: L.setdefault(name.split('.')[-1], []).append(x)          # the LoRA layers by kind

    def total():
        s = 0.
        for r in rows:
            ids = torch.tensor([r['prompt'] + r['reply']], device=device); lg = m(input_ids=ids, logits_to_keep=len(r['reply']) + 1).logits[0, :-1].float()
            s += float((torch.softmax(lg, -1).gather(1, ids[0, len(r['prompt']):, None])[:, 0].double().cpu() - torch.tensor(r['p'], dtype=torch.float64)).abs().sum())
        return s
    n = sum(len(r['p']) for r in rows); part = {}
    with torch.no_grad():
        on = total() / n
        with m.disable_adapter(): off = total() / n
        for kind, X in sorted(L.items()):
            keep = [dict(x.scaling) for x in X]; [x.scaling.update({k: 0. for k in x.scaling}) for x in X]; part[kind] = total() / n; [x.scaling.update(k) for x, k in zip(X, keep)]
    return dict(with_adapter=on, without_adapter=off, without_kind=part, tokens=n, replies=len(rows))


def judge(d): return dict(d, ok=bool(d['with_adapter'] < NEAR and d['without_adapter'] > FACTOR * d['with_adapter'] and d['without_kind'] and min(d['without_kind'].values()) > d['with_adapter']))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('part', choices=['sample', 'compare']); ap.add_argument('--model', required=True); ap.add_argument('--adapter', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--work', choices=list(WORK)); ap.add_argument('--tokens'); a = ap.parse_args()
    if a.part == 'sample': r = with_vllm(a.model, a.adapter, a.work or ap.error('--work is needed'))
    else: r = judge(with_peft(a.model, a.adapter, json.loads(Path(a.tokens or ap.error('--tokens is needed')).read_text()))); print('agreement:', r, flush=True)
    Path(a.out).write_text(json.dumps(r))


if __name__ == '__main__': main()
