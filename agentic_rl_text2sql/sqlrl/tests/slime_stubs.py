"""Make slime's rollout modules importable on a CPU box without torch/ray/sglang/transformers.

Only *missing* third-party modules are replaced; slime's own code is imported for real, so the e2e
test exercises slime's actual generate_and_rm_group, validate_rollout_id_annotated, BatchBuilder.convert
and build_dp_schedule.
"""

import importlib.abc
import importlib.machinery
import os
import sys
import types


class _Any:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Any()

    def __getattr__(self, n):
        return _Any()


class _DummyModule(types.ModuleType):
    __path__ = []

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return type(n, (_Any,), {})


_STUB_ROOTS = {"tqdm", "aiohttp", "sympy", "pylatexenc", "math_verify", "latex2sympy2", "word2number", "ray"}


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        root = name.split(".")[0]
        if root in _STUB_ROOTS:
            try:
                if importlib.machinery.PathFinder.find_spec(root) is not None:
                    return None  # real package available: use it
            except Exception:
                pass
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        return _DummyModule(spec.name)

    def exec_module(self, module):
        pass


def install():
    if getattr(install, "done", False):
        return
    from fakes import install_slime_import_stubs

    sys.meta_path.append(_Finder())
    install_slime_import_stubs()
    contracts = os.path.join(os.environ.get("SLIME_DIR", "/home/claude/arl/slime"), "tests", "plugin_contracts")
    sys.path.insert(0, contracts)
    from _shared import install_stubs

    install_stubs(with_sglang_router=True, with_transformers=True)
    import torch

    if getattr(torch, "__sqlrl_stub__", False) and not hasattr(torch, "cuda"):
        torch.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    install.done = True


def install_generate_state(args, tokenizer):
    """Pre-seed slime's GenerateState singleton (its __init__ would load an HF tokenizer)."""
    import asyncio

    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.async_utils import AsyncPacer

    st = GenerateState.__new__(GenerateState)
    st.args = args
    st.tokenizer = tokenizer
    st.processor = None
    st.semaphore = asyncio.Semaphore(64)
    st.generation_pacer = AsyncPacer()
    st.sampling_params = {}
    st.dp_counts = [0]
    st.dp_rank = 0
    st.reset()
    type(GenerateState)._instances[GenerateState] = st
    return st
