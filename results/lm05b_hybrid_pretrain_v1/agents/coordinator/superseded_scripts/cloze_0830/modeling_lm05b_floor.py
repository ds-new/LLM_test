"""Custom code of an lm05b export (load with trust_remote_code=True; written 2026-12-31 for the official lm-eval CLI).

transformers' Qwen3.5 text model (Qwen3_5ForCausalLM, model_type qwen3_5_text) is lm05b's architecture except for one
line of the training forward (lm05b/model/gdn.py, gdn_g_floor): the GDN per-token log-decay g is floored,
g = max(g, -floor), with floor = config.lm05b_g_floor (20.0 for the main run; exp(-20) ~ 2e-9 is already a full reset).
transformers 5.27.1 computes g without the floor (Qwen3_5GatedDeltaNet.forward) and passes it as the keyword g= to the
two kernel entry points torch_chunk_gated_delta_rule and torch_recurrent_gated_delta_rule, which the forward looks up
in its own module when it runs. This file wraps those two entry points so that g is floored before any kernel (the
torch reference, fla or a hub kernel behind them) sees it. Nothing else changes.

CALLS counts the wrapped calls, so a check can prove that the floor was applied; FLOOR holds the value in force
(None before an lm05b export is built in this process). A model built without config.lm05b_g_floor is refused.
"""
import transformers.models.qwen3_5.modeling_qwen3_5 as _mq
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

CALLS = {"chunk": 0, "recurrent": 0}
FLOOR = {"value": None}


def _wrap(fn, key):
    if getattr(fn, "_lm05b_floor_wrapped", False):
        return fn

    def floored(*args, **kwargs):
        f = FLOOR["value"]
        if f is not None and f > 0:
            kwargs["g"] = kwargs["g"].clamp(min=-f)  # KeyError if a caller ever passes g positionally: loud, not silent
        CALLS[key] += 1
        return fn(*args, **kwargs)

    floored._lm05b_floor_wrapped = True
    floored.__wrapped__ = fn
    return floored


_mq.torch_chunk_gated_delta_rule = _wrap(_mq.torch_chunk_gated_delta_rule, "chunk")
_mq.torch_recurrent_gated_delta_rule = _wrap(_mq.torch_recurrent_gated_delta_rule, "recurrent")


class Lm05bFloorForCausalLM(Qwen3_5ForCausalLM):
    def __init__(self, config):
        f = float(getattr(config, "lm05b_g_floor"))  # AttributeError without it: refused
        if f <= 0:
            raise ValueError("lm05b_g_floor must be > 0, got %r" % f)
        if FLOOR["value"] is not None and FLOOR["value"] != f:
            raise ValueError("an lm05b export with floor %r is already loaded in this process" % FLOOR["value"])
        super().__init__(config)
        FLOOR["value"] = f
