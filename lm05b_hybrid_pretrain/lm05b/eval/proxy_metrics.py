"""Continuous metrics from per-choice likelihoods, for evaluating small models.

At small scale, discrete accuracy on multiple-choice benchmarks sits near chance and is noisy. DataDecide
(Magnusson et al. 2025, arXiv 2504.11393, Table "Proxy Metric Definitions") found that the likelihood of the
answer options, normalized by the number of characters, predicts which of two pretraining setups wins at 1B
better than, or as well as, accuracy measured on the small models; CORRECT_PROB made HumanEval and MBPP
predictable where accuracy was not. Definitions (P_c = exp(log P(c | context) / chars(c)) for the per-char
variants, averaged over items):

    correct_prob       P(correct)
    norm_correct_prob  P(correct) / sum_c P(c)
    total_prob         sum_c P(c)
    margin             P(correct) - max_{c != correct} P(c)
    acc                1[argmax_c P(c) == correct]

Also reported: gold_bpb = sum(-log2 P(correct continuation)) / sum(UTF-8 bytes of it), which is independent of
the tokenizer, and raw (unnormalized) accuracy.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence


def item_metrics(lls: Sequence[float], conts: Sequence[str], gold: int) -> dict:
    # characters of the answer text without the leading delimiter, as lm-eval's acc_norm counts them (so
    # acc_per_char equals acc_norm); the gold BPB below counts every byte that was scored
    chars = [max(1, len(c.lstrip())) for c in conts]
    per_char = [ll / n for ll, n in zip(lls, chars)]
    p = [math.exp(x) for x in per_char]
    others = [p[i] for i in range(len(p)) if i != gold]
    tot = sum(p)
    return {
        "acc_raw": float(max(range(len(lls)), key=lambda i: lls[i]) == gold),
        "acc_per_char": float(max(range(len(p)), key=lambda i: p[i]) == gold),
        "correct_prob_per_char": p[gold],
        "norm_correct_prob_per_char": p[gold] / tot if tot > 0 else 0.0,
        "total_prob_per_char": tot,
        "margin_per_char": p[gold] - (max(others) if others else 0.0),
        "_gold_nll": -lls[gold],
        "_gold_bytes": len(conts[gold].encode("utf-8")),
    }


def aggregate(items: Iterable[dict]) -> dict:
    items = list(items)
    if not items:
        return {}
    keys = [k for k in items[0] if not k.startswith("_")]
    out = {k: sum(it[k] for it in items) / len(items) for k in keys}
    nb = sum(it["_gold_bytes"] for it in items)
    out["gold_bpb"] = sum(it["_gold_nll"] for it in items) / (math.log(2) * nb) if nb else float("nan")
    out["n"] = len(items)
    return out


# ------------------------------------------------------------------ lm-evaluation-harness logged samples
def _pair(arg) -> tuple[str, str]:
    """(context, continuation) from one logged request argument, across lm-eval versions."""
    if isinstance(arg, dict):          # {"arg_0": ctx, "arg_1": cont}
        vals = [arg[k] for k in sorted(arg)]
        return str(vals[0]), str(vals[1])
    return str(arg[0]), str(arg[1])


def _ll(resp) -> float:
    """The log-likelihood from one logged response: (ll, is_greedy), [ll, greedy], [[ll, greedy]] or ll."""
    x = resp
    while isinstance(x, (list, tuple)):
        x = x[0]
    return float(x)


def _gold_index(target, conts: list[str]) -> Optional[int]:
    if isinstance(target, bool):
        return int(target)
    if isinstance(target, int):
        return target
    if isinstance(target, (list, tuple)) and target:
        return _gold_index(target[0], conts)
    if isinstance(target, str):
        t = target.strip()
        if t.lstrip("-").isdigit():
            return int(t)
        for i, c in enumerate(conts):
            if c.strip() == t:
                return i
    return None


def _explicit_index(target) -> Optional[int]:
    """The gold index when the target is one (an int, a bool or a digit string, alone or first in a list)."""
    if isinstance(target, (list, tuple)):
        return _explicit_index(target[0]) if target else None
    if isinstance(target, bool):
        return int(target)
    if isinstance(target, int):
        return target
    if isinstance(target, str) and target.strip().lstrip("-").isdigit():
        return int(target.strip())
    return None


def _gold_from_acc(sample: dict, lls: list[float]) -> Optional[int]:
    """The gold index from the sample's own logged acc, for tasks whose options sit in the context."""
    acc = sample.get("acc")
    if isinstance(acc, (list, tuple)):
        acc = acc[0] if acc else None
    if acc is None:
        return None
    best = max(range(len(lls)), key=lambda i: lls[i])    # first maximum, as np.argmax
    if float(acc) >= 0.5:
        return best
    return 1 - best if len(lls) == 2 else None


def sample_items(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split logged samples into multiple-choice items (item_metrics) and single-continuation ones (gold nll)."""
    mc, single = [], []
    for s in samples:
        args = s.get("arguments")
        if isinstance(args, dict):
            args = [args[k] for k in sorted(args, key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else k)]
        resps = s.get("filtered_resps") or s.get("resps")
        if not args or not resps or len(args) != len(resps):
            continue
        pairs = [_pair(a) for a in args]
        lls = [_ll(r) for r in resps]
        if len(pairs) == 1:
            single.append({"_gold_nll": -lls[0], "_gold_bytes": len(pairs[0][1].encode("utf-8"))})
            continue
        conts = [c for _, c in pairs]
        target = s.get("target")
        gold = _explicit_index(target)
        if gold is None and len(set(conts)) < len(conts):
            # the options differ in the context and share one continuation (winogrande), so the target
            # names no option; lm-eval's gold there is doc_to_text's index, recovered from the logged acc
            gold = _gold_from_acc(s, lls)
        elif gold is None:
            gold = _gold_index(target, conts)
        if gold is None or not 0 <= gold < len(lls):
            continue
        mc.append(item_metrics(lls, conts, gold))
    return mc, single


def task_proxy_metrics(samples: list[dict]) -> dict:
    mc, single = sample_items(samples)
    if mc:
        return aggregate(mc)
    if single:
        nb = sum(it["_gold_bytes"] for it in single)
        return {"gold_bpb": sum(it["_gold_nll"] for it in single) / (math.log(2) * nb) if nb else float("nan"),
                "n": len(single)}
    return {}
