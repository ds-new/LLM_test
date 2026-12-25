"""lm-evaluation-harness adapter for native lm05b checkpoints (works for every config, exportable or not).

    pip install lm_eval
    python -m lm05b.eval.lm_eval_wrapper --ckpt runs/x/ckpt/step_00047684 --tokenizer tokenizer \
        --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,boolq,lambada_openai,cmmlu,ceval-valid \
        --batch_size 16 --out results.json
For HF-exportable configs you can instead export (lm05b.tools.export_hf) and run `lm_eval --model hf`.
Every document is prefixed with the <|endoftext|> separator, matching how documents start during pre-training.
"""
from __future__ import annotations

import argparse
import json
from typing import Optional

import torch
import torch.nn.functional as F


def _build_lm_class():
    from lm_eval.api.model import LM

    class LM05B(LM):
        def __init__(self, ckpt: str, tokenizer: str, device: str = "cuda", batch_size: int = 16,
                     max_length: int = 4096, dtype: str = "bfloat16"):
            super().__init__()
            from transformers import AutoTokenizer

            from ..train_utils import load_model_from_checkpoint

            self.model, self.cfg = load_model_from_checkpoint(ckpt)
            self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
            self.model.to(self.dev).eval()
            self.tok = AutoTokenizer.from_pretrained(tokenizer)
            self.bs = int(batch_size)
            self.max_length = int(max_length)
            self.sep = self.cfg.sep_token_id if self.cfg.sep_token_id >= 0 else self.tok.eos_token_id
            self.amp_dtype = getattr(torch, dtype)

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
            with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.dev.type == "cuda"):
                logits = self.model(ids)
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
                    with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.dev.type == "cuda"):
                        nxt = int(self.model(x)[0, -1].argmax())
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--num_fewshot", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--out", default="lm_eval_results.json")
    args = ap.parse_args()
    import lm_eval

    LM05B = _build_lm_class()
    lm = LM05B(args.ckpt, args.tokenizer, batch_size=args.batch_size, max_length=args.max_length)
    res = lm_eval.simple_evaluate(model=lm, tasks=args.tasks.split(","), num_fewshot=args.num_fewshot,
                                  limit=args.limit)
    with open(args.out, "w") as f:
        json.dump(res["results"], f, indent=2, default=str)
    for task, metrics in res["results"].items():
        shown = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
        print(task, shown)


if __name__ == "__main__":
    main()
