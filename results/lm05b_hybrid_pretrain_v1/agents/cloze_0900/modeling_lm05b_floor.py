"""Custom code of an lm05b export (load with trust_remote_code=True). v3, 2026-12-31 10:10, after the red-team reviews
rt_check_0830 (blocking 1, important 2) and rt_check_0930 (important 5, minor 1-3): the floor itself is unchanged from
v1; v2 added the evidence; v3 starts each evidence line on a new line (tqdm bars do not end theirs), counts the clamped
elements on the CPU at every call (no CUDA read at exit) and no longer touches torch's TF32 flags (NVIDIA_TF32_OVERRIDE=0
in env_0900.sh does that for every model alike).

transformers' Qwen3.5 text model (Qwen3_5ForCausalLM, model_type qwen3_5_text) is lm05b's architecture except for one
line of the training forward (lm05b/model/gdn.py, gdn_g_floor): the GDN per-token log-decay g is floored,
g = max(g, -floor), with floor = config.lm05b_g_floor (20.0 for the main run; exp(-20) ~ 2e-9 is already a full reset).
transformers 5.27.1 computes g without the floor (Qwen3_5GatedDeltaNet.forward) and passes it as the keyword g= to the
two kernel entry points torch_chunk_gated_delta_rule and torch_recurrent_gated_delta_rule, which the forward looks up
in its own module when it runs. This file replaces those two module-level names with wrappers that floor g first; the
original entry points (transformers' fallback decorator: fla on CUDA, the torch reference on CPU) then see the floored g.
Load with use_kernels=False and USE_HUB_KERNELS=NO.

Evidence that the floor was applied (one model per process):
  CALLS[(entry, device type)]  wrapped calls;   CLAMPED[device type]  elements with g < -floor before the clamp;
  stderr, once, at the first floored call, on a line of its own:
    [lm05b_floor] first call: entry=... floor=... device=... dtype=... shape=... clamped=N of M implementation=... env=...
  stderr at exit, on a line of its own:
    [lm05b_floor] summary: chunk=N recurrent=N clamped=N floor=F
FLOOR holds the value in force (None until an lm05b export is built in this process; a check may set it to None to
switch the floor off). A model built without config.lm05b_g_floor is refused.
"""
import atexit
import inspect
import os
import sys

import transformers.models.qwen3_5.modeling_qwen3_5 as _mq
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

CALLS = {}
CLAMPED = {}
FLOOR = {"value": None}
FIRST = {"done": False}
ENV_KEYS = ("USE_HUB_KERNELS", "TRITON_F32_DEFAULT", "FLA_TRIL_PRECISION", "NVIDIA_TF32_OVERRIDE", "TRITON_CACHE_DIR")


def _implementation(fn, device_type):
    """Which function transformers' fallback decorator around fn runs for this device type (best effort: the entry point
    can be a plain function or, with the kernels package, a callable object; the decorator's internals are not an API)."""
    todo, seen = [fn], set()
    while todo and len(seen) < 12:
        cand = todo.pop(0)
        if cand is None or id(cand) in seen:
            continue
        seen.add(id(cand))
        todo += [getattr(cand, "forward", None), getattr(cand, "__wrapped__", None), getattr(cand, "func", None)]
        try:
            nl = inspect.getclosurevars(getattr(cand, "__func__", cand)).nonlocals
        except TypeError:
            continue
        impl, tf = nl.get("implementation"), nl.get("torch_function")
        if impl is None or tf is None:
            todo.append(nl.get("func"))  # kernels' Func.forward holds the decorated function as `func`
            continue
        sup, new = nl.get("supported_devices"), nl.get("is_new_implementation")
        use = impl if (new and (sup is None or device_type in sup)) else tf
        return "%s.%s" % (getattr(use, "__module__", "?"), getattr(use, "__qualname__", "?"))
    return "unknown (%s)" % type(fn).__name__


def calls_total(entry):
    return sum(n for (e, _d), n in CALLS.items() if e == entry)


def clamped_total():
    return sum(CLAMPED.values())


def _wrap(fn, key):
    if getattr(fn, "_lm05b_floor_wrapped", False):
        return fn

    def floored(*args, **kwargs):
        g = kwargs["g"]  # KeyError if a caller ever passes g positionally: loud, not silent
        dt = g.device.type
        f = FLOOR["value"]
        if f is not None and f > 0:
            below = int((g < -f).sum().item())
            CLAMPED[dt] = CLAMPED.get(dt, 0) + below
            kwargs["g"] = g.clamp(min=-f)
            if not FIRST["done"]:
                FIRST["done"] = True
                print("\n[lm05b_floor] first call: entry=%s floor=%s device=%s dtype=%s shape=%s clamped=%d of %d "
                      "implementation=%s env=%s"
                      % (key, f, g.device, g.dtype, tuple(g.shape), below, g.numel(), _implementation(fn, dt),
                         ",".join("%s:%s" % (k, os.environ.get(k)) for k in ENV_KEYS)), file=sys.stderr, flush=True)
        CALLS[(key, dt)] = CALLS.get((key, dt), 0) + 1
        return fn(*args, **kwargs)

    floored._lm05b_floor_wrapped = True
    floored.__wrapped__ = fn
    return floored


def _summary():
    if CALLS:
        print("\n[lm05b_floor] summary: chunk=%d recurrent=%d clamped=%d floor=%s"
              % (calls_total("chunk"), calls_total("recurrent"), clamped_total(), FLOOR["value"]),
              file=sys.stderr, flush=True)


atexit.register(_summary)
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
