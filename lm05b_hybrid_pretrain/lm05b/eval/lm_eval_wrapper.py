"""lm-evaluation-harness adapter: one request path for native lm05b checkpoints and for Hugging Face models.

Both backends go through the same code: every request starts with the model's end-of-text token (as documents
start in pre-training), trailing spaces move from the context to the continuation, requests are batched by length
and scored in bf16 (a Hugging Face model in the dtype it was loaded in). Only the forward pass, the tokenizer and that
precision differ, so an lm05b checkpoint and a baseline such as a Pythia checkpoint are compared under identical handling.

The default suite is the cloze-style one for small models: multiple-choice tasks scored by the likelihood of each
answer text (MMLU in its continuation form, not letter choices, which sit near chance at this scale), plus LAMBADA.
Besides lm-eval's own metrics, the continuous DataDecide proxies (proxy_metrics.py: correct / normalized-correct /
total probability per character, margin) and the gold-answer BPB are computed from the per-sample likelihoods.

    python -m lm05b.eval.lm_eval_wrapper --ckpt runs/x/ckpt/step_00028612 --tokenizer /root/autodl-tmp/tokenizer --out r.json
    python -m lm05b.eval.lm_eval_wrapper --hf /root/autodl-tmp/models/pythia-410m/step19000 \
        --hf_tokenizer /root/autodl-tmp/models/pythia-410m/main --out r.json
Tasks run one at a time; a task that fails (for example its dataset does not load) is recorded and skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from typing import Optional

import torch
import torch.nn.functional as F

from .proxy_metrics import task_proxy_metrics

CLOZE_SUITE = ["lambada_openai", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa",
               "social_iqa", "boolq", "mmlu_continuation"]


class NativeBackend:
    def __init__(self, ckpt: str, tokenizer: str, device: torch.device):
        from transformers import AutoTokenizer

        from ..train_utils import load_model_from_checkpoint

        self.model, self.cfg = load_model_from_checkpoint(ckpt)
        self.model.to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.sep = self.cfg.sep_token_id if self.cfg.sep_token_id >= 0 else self.tok.eos_token_id
        self.name = os.path.abspath(ckpt)

    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(ids)


class HFBackend:
    def __init__(self, path: str, tokenizer: Optional[str], device: torch.device, dtype="auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .bpb_text import hf_dtype

        self.tok = AutoTokenizer.from_pretrained(tokenizer or path)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else hf_dtype(path, dtype)   # as saved: fp16 for Pythia
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype).to(device).eval()
        self.sep = self.tok.eos_token_id
        self.name = os.path.abspath(path)

    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=ids).logits


def amp_enabled(backend, device: torch.device) -> bool:
    """bf16 autocast for lm05b checkpoints only. A Hugging Face backend carries the dtype its weights were loaded in
    (fp16 for Pythia) and runs in it, as lm-eval's own HF model does: autocast to bf16 would redo its matmuls in bf16,
    which left Pythia-410M step143000 at 0.4840 on LAMBADA against 0.5170 for lm-eval's CLI in fp16 (2026-12-25)."""
    return device.type == "cuda" and not isinstance(getattr(backend, "dtype", None), torch.dtype)


def _build_lm_class():
    from lm_eval.api.model import LM

    class LM05B(LM):
        def __init__(self, backend, device: torch.device, batch_size: int = 16, max_length: int = 2048,
                     dtype: str = "bfloat16"):
            super().__init__()
            self.b = backend
            self.tok = backend.tok
            self.sep = backend.sep
            self.dev = device
            self.bs = int(batch_size)
            self.max_length = int(max_length)
            self.amp_dtype = getattr(torch, dtype)
            self.amp_enabled = amp_enabled(backend, device)

        # ------------------------------------------------------------ helpers
        def _enc(self, s: str) -> list[int]:
            return self.tok(s, add_special_tokens=False)["input_ids"]

        def _encode_pair(self, context: str, continuation: str):
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]
            whole = self._enc(context + continuation)
            ctx = self._enc(context)
            return [self.sep] + ctx, whole[len(ctx):]

        @torch.no_grad()
        def _logprobs(self, seqs: list[list[int]]) -> list[torch.Tensor]:
            out = []
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), self.sep, dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, :len(s)] = torch.tensor(s)
            ids = ids.to(self.dev)
            with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                logits = self.b.logits(ids)
            lp = F.log_softmax(logits.float(), dim=-1)
            for i, s in enumerate(seqs):
                out.append(lp[i, :len(s)].cpu())
            return out

        # ------------------------------------------------------------ API
        def loglikelihood(self, requests):
            items = []
            for r in requests:
                ctx, cont = r.args
                c, k = self._encode_pair(ctx, cont)
                seq = (c + k)[-(self.max_length + 1):]
                items.append((seq, len(k)))
            order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
            res: list[Optional[tuple[float, bool]]] = [None] * len(items)
            for b in range(0, len(order), self.bs):
                idx = order[b:b + self.bs]
                seqs = [items[i][0][:-1] for i in idx]
                lps = self._logprobs(seqs)
                for i, lp in zip(idx, lps):
                    seq, n = items[i]
                    tgt = torch.tensor(seq[-n:])
                    rows = lp[-n:]
                    ll = rows.gather(1, tgt.unsqueeze(1)).sum().item()
                    greedy = bool((rows.argmax(-1) == tgt).all())
                    res[i] = (ll, greedy)
            return res

        def loglikelihood_rolling(self, requests):
            res = []
            W = self.max_length
            for r in requests:
                toks = [self.sep] + self._enc(r.args[0])
                total, pos = 0.0, 1
                while pos < len(toks):
                    end = min(len(toks), pos + W)      # predict toks[pos:end]
                    start = max(0, end - W - 1)        # as much left context as fits
                    window = toks[start:end]
                    lp = self._logprobs([window[:-1]])[0]
                    k = end - pos
                    tgt = torch.tensor(window[-k:])
                    total += lp[-k:].gather(1, tgt.unsqueeze(1)).sum().item()
                    pos = end
                res.append(total)
            return res

        @torch.no_grad()
        def generate_until(self, requests):
            out = []
            for r in requests:
                ctx, kw = r.args
                until = kw.get("until", []) or []
                if isinstance(until, str):
                    until = [until]
                max_new = int(kw.get("max_gen_toks", 256))
                ids = ([self.sep] + self._enc(ctx))[-(self.max_length - max_new):]
                gen: list[int] = []
                for _ in range(max_new):
                    x = torch.tensor([ids + gen], device=self.dev)
                    with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                        nxt = int(self.b.logits(x)[0, -1].argmax())
                    if nxt == self.sep:
                        break
                    gen.append(nxt)
                    text = self.tok.decode(gen)
                    if any(u in text for u in until):
                        break
                text = self.tok.decode(gen)
                for u in until:
                    if u in text:
                        text = text.split(u)[0]
                out.append(text)
            return out

    return LM05B


def _scalars(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def run_suite(lm, tasks: list[str], num_fewshot: Optional[int], limit: Optional[float]) -> dict:
    import lm_eval

    out = {"lm_eval": {}, "proxy": {}, "failed": {}}
    for task in tasks:
        t0 = time.time()
        try:
            res = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=num_fewshot, limit=limit,
                                          log_samples=True)
        except Exception as e:  # a dataset that does not load must not stop the other tasks
            out["failed"][task] = f"{type(e).__name__}: {e}"
            print(f"[eval] {task} failed: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            continue
        for name, metrics in res["results"].items():
            out["lm_eval"][name] = _scalars(metrics)
        samples = res.get("samples") or {}
        group_items = []
        for name, ss in samples.items():
            out["proxy"][name] = task_proxy_metrics(ss)
            group_items += ss
        if len(samples) > 1:                       # a group (mmlu_continuation): proxies over all its items
            out["proxy"][task] = task_proxy_metrics(group_items)
        shown = {k: round(v, 4) for k, v in out["lm_eval"].get(task, {}).items() if isinstance(v, float)}
        prox = {k: round(v, 4) for k, v in out["proxy"].get(task, {}).items() if isinstance(v, float)}
        print(f"[eval] {task} ({time.time() - t0:.0f}s) {shown} proxy {prox}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="native lm05b checkpoint")
    g.add_argument("--hf", help="Hugging Face model directory")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer", help="lm05b tokenizer (with --ckpt)")
    ap.add_argument("--hf_tokenizer", default=None, help="tokenizer directory for --hf (default: the model's)")
    ap.add_argument("--tasks", default=",".join(CLOZE_SUITE))
    ap.add_argument("--num_fewshot", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--out", default="lm_eval_results.json")
    ap.add_argument("--dtype", default="auto", help="for --hf: auto (as saved; fp16 for Pythia), bf16, fp16 or fp32")
    ap.add_argument("--task_data", default=os.environ.get("LM05B_TASK_DATA"),
                    help="folder of local parquet copies (lm05b.eval.task_data) read in place of the Hub")
    args = ap.parse_args()
    if args.task_data:
        from lm05b.eval.task_data import redirect
        print(f"[eval] local task data for: {redirect(args.task_data)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = (NativeBackend(args.ckpt, args.tokenizer, device) if args.ckpt
               else HFBackend(args.hf, args.hf_tokenizer, device, args.dtype))
    LM05B = _build_lm_class()
    lm = LM05B(backend, device, batch_size=args.batch_size, max_length=args.max_length)
    tasks = [t for t in args.tasks.split(",") if t]
    res = run_suite(lm, tasks, args.num_fewshot, args.limit)
    res["config"] = {"model": backend.name, "tasks": tasks, "num_fewshot": args.num_fewshot, "limit": args.limit,
                     "max_length": args.max_length, "batch_size": args.batch_size, "task_data": args.task_data,
                     "dtype": str(getattr(backend, "dtype", "bfloat16"))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
