"""Raw answers from the starting model or from LoRA adapters of a run, with vLLM 0.11.0. One process per GPU; shard i of k takes every k-th task.
Writes text only: nothing is parsed or scored here, so an evaluation of a running experiment shows no result.
usage: CUDA_VISIBLE_DEVICES=0 python -m apx.sample --model PATH --split test --work six --n 8 --seed 42 --shard 0/2 --out start=DIR   (starting model)
       CUDA_VISIBLE_DEVICES=0 python -m apx.sample --model PATH --split test --work six --n 8 --seed 42 --shard 0/2 --out ADAPTER=DIR [ADAPTER=DIR ...]
then   python -m apx.sample --join DIR [DIR ...] --split test --n 8            (joins the shards of each directory into <split>.jsonl)"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from . import tasks
from .settings import AUDIT_PER_FAMILY, DEV_PER_FAMILY, TEST_PER_FAMILY, WORK

PER_FAMILY = dict(audit=AUDIT_PER_FAMILY, dev=DEV_PER_FAMILY, test=TEST_PER_FAMILY)


def request_seed(seed, t): return int.from_bytes(hashlib.sha256(f"sample|{seed}|{t['split']}|{t['family']}|{t['index']}".encode()).digest()[:4], 'big') & 0x7fffffff


def engine(model, limit, seed, lora=False, gmu=.85):
    from vllm import LLM
    return LLM(model=model, dtype='bfloat16', max_model_len=1024 + limit, gpu_memory_utilization=gmu, seed=seed, enable_prefix_caching=True, **(dict(enable_lora=True, max_loras=1, max_lora_rank=64) if lora else {}))


def answers(llm, T, n, seed, limit, lora=None, work='six'):
    """-> one row per task: {family, index, prompt_tokens, answers: [{text, finish, tokens, end}]}; end: id of the token that ended the reply (some models
    have two such tokens, and the tokenizer names only one of them), None when the limit cut it"""
    from vllm import SamplingParams
    tok = llm.get_tokenizer(); P = [dict(prompt_token_ids=tok.apply_chat_template([dict(role='user', content=tasks.prompt(t, work))], add_generation_prompt=True, tokenize=True)) for t in T]
    S = [SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=limit, seed=request_seed(seed, t)) for t in T]
    return [dict(family=t['family'], index=t['index'], prompt_tokens=len(r.prompt_token_ids), answers=[dict(text=o.text, finish=o.finish_reason, tokens=len(o.token_ids), end=int(o.token_ids[-1]) if o.finish_reason == 'stop' else None) for o in r.outputs]) for t, r in zip(T, llm.generate(P, S, use_tqdm=False, lora_request=lora), strict=True)]


def sample(a):
    i, k = map(int, a.shard.split('/')); mine = tasks.split_tasks(a.split, PER_FAMILY[a.split])[i::k]
    todo = [(ad, Path(d)) for ad, d in (o.split('=', 1) for o in a.out) if not (Path(d) / f'{a.split}.{i}of{k}.jsonl').exists()]
    if not todo: print('nothing to do'); return
    llm = engine(a.model, a.max_response, a.seed, any(ad != 'start' for ad, _ in todo), a.gmu)
    for j, (ad, d) in enumerate(todo):
        if ad == 'start': R = answers(llm, mine, a.n, a.seed, a.max_response, work=a.work)
        else:
            from vllm.lora.request import LoRARequest
            R = answers(llm, mine, a.n, a.seed, a.max_response, LoRARequest(str(Path(ad).resolve()), j + 1, str(Path(ad).resolve())), work=a.work)
        d.mkdir(parents=True, exist_ok=True); f = d / f'{a.split}.{i}of{k}.jsonl'
        with open(f'{f}.tmp', 'w') as h: h.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in R)
        os.replace(f'{f}.tmp', f); print('wrote', f, flush=True)


def join(a):
    want = [(t['family'], t['index']) for t in tasks.split_tasks(a.split, PER_FAMILY[a.split])]
    for d in map(Path, a.join):
        out = d / f'{a.split}.jsonl'
        if out.exists(): continue
        parts = sorted(d.glob(f'{a.split}.*of*.jsonl')); rows = {}
        for p in parts:
            for x in p.read_text().splitlines(): r = json.loads(x); rows[(r['family'], r['index'])] = r
        if set(rows) != set(want) or any(len(r['answers']) != a.n for r in rows.values()): raise SystemExit(f'incomplete evaluation in {d}: {len(rows)} of {len(want)} tasks')
        with open(f'{out}.tmp', 'w') as h: h.writelines(json.dumps(rows[w], ensure_ascii=False) + '\n' for w in want)
        os.replace(f'{out}.tmp', out)
        for p in parts: p.unlink()
        print('joined', out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--split', required=True, choices=list(PER_FAMILY)); ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--shard', default='0/1'); ap.add_argument('--out', nargs='*', default=[]); ap.add_argument('--join', nargs='*')
    ap.add_argument('--max-response', type=int, default=1024); ap.add_argument('--gmu', type=float, default=.85); ap.add_argument('--work', choices=list(WORK)); a = ap.parse_args()
    if not a.join and not a.work: ap.error('--work is needed')
    join(a) if a.join else sample(a)


if __name__ == '__main__': main()
