"""v6.3 种子补丁草稿（training.seeds_v6_3.seed_semantics；launch.py 的 R5 待用户决定）。**未在服务器上验证；C3 彩排里验证后才可用于正式训练。**

v6.3 H22（2026-12-20 用户签字）：采用。作用（只在环境变量 R2_SEED_PATCH=1 时生效；由 launch 把本目录加到训练子进程的 PYTHONPATH，
Ray 的本地 worker 继承——raylet 继承 verl 子进程的环境）：
- vLLM 采样种子：verl 0.6.1 的 vllm_rollout_spmd 以 LLM(seed=config.get("seed", 0)) 起引擎，RolloutConfig 没有 seed 字段。这里在 vllm 的
  vllm.entrypoints.llm 模块载入后包一层 LLM.__init__：seed 换成 R2_SAMPLING_SEED（整数）。
- LoRA 初始化：在 peft 的 get_peft_model 载入后包一层：调用前 torch.manual_seed(R2_LORA_INIT_SEED)，各 rank 用同一个种子（初始化一致）。
每次生效都在 stderr 打一行 "[r2-seed-patch] …"，并在 R2_RUN_DIR/seed_patch.jsonl 追加一行 {kind, seed, pid}（随回传包带回，验收端核对
vllm 与 lora 两类都出现过、种子等于登记值）。
"""
import importlib.abc
import importlib.util
import os
import sys

TARGETS = ('vllm.entrypoints.llm', 'peft.mapping', 'peft.mapping_func', 'peft')
EVIDENCE = 'seed_patch.jsonl'


def _int_env(name):
    v = os.environ.get(name, '')
    return int(v) if v.strip().lstrip('-').isdigit() else None


def _note(msg, kind=None, seed=None):
    try:
        sys.stderr.write(f'[r2-seed-patch] {msg}\n')
    except Exception:
        pass
    run = os.environ.get('R2_RUN_DIR', '')
    if kind and run:
        try:
            import json
            with open(os.path.join(run, EVIDENCE), 'a') as f:
                f.write(json.dumps(dict(kind=kind, seed=seed, pid=os.getpid())) + '\n')
        except Exception:
            pass


def patch_module(name, module):
    """对已载入的模块打补丁；返回是否打了。"""
    if name == 'vllm.entrypoints.llm' and hasattr(module, 'LLM') and not getattr(module.LLM.__init__, '_r2_seed_patch', False):
        seed = _int_env('R2_SAMPLING_SEED')
        if seed is None:
            return False
        orig = module.LLM.__init__

        def __init__(self, *a, **k):
            k['seed'] = seed
            _note(f'vllm LLM seed={seed}', 'vllm', seed)
            return orig(self, *a, **k)
        __init__._r2_seed_patch = True
        module.LLM.__init__ = __init__
        return True
    if name in ('peft.mapping', 'peft.mapping_func', 'peft') and hasattr(module, 'get_peft_model') and not getattr(module.get_peft_model, '_r2_seed_patch', False):
        seed = _int_env('R2_LORA_INIT_SEED')
        if seed is None:
            return False
        orig = module.get_peft_model

        def get_peft_model(*a, **k):
            import torch
            torch.manual_seed(seed)
            _note(f'lora init seed={seed}', 'lora', seed)
            return orig(*a, **k)
        get_peft_model._r2_seed_patch = True
        module.get_peft_model = get_peft_model
        return True
    return False


class _Finder(importlib.abc.MetaPathFinder):
    targets, patch = TARGETS, staticmethod(patch_module)

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.targets:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        exec_module = loader.exec_module

        def patched_exec(module):
            exec_module(module)
            self.patch(fullname, module)
        loader.exec_module = patched_exec
        return spec


def install():
    if os.environ.get('R2_SEED_PATCH') != '1':
        return False
    for name in TARGETS:                    # 已经载入的直接打
        if name in sys.modules:
            patch_module(name, sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return True



# ---------------------------------------------------------------- GLM-4 in vLLM 0.11.0 (added for Addendum A2, 2026-12-24)
# vLLM lists the LoRA modules of GLM-4's MLP as gate_proj and up_proj, but the released model, and so every adapter trained on it, has ONE module there,
# gate_up_proj, as in Phi-3. Unpatched, vLLM refuses such an adapter from a file and fails on one that verl hands over in memory. The mapping is corrected when
# the module is loaded, in every process that has this directory on its PYTHONPATH (all jobs of apx/chain.py). Nothing else changes; other models are not touched.
GLM = 'vllm.model_executor.models.glm4'


def patch_glm(name, module):
    c = getattr(module, 'Glm4ForCausalLM', None)
    m = getattr(c, 'packed_modules_mapping', None)
    if not m or m.get('gate_up_proj') != ['gate_proj', 'up_proj']:
        return False
    c.packed_modules_mapping = {**m, 'gate_up_proj': ['gate_up_proj']}
    _note('GLM-4: LoRA module gate_up_proj', 'glm_lora', 1)
    return True


class _Glm(_Finder):
    targets, patch = (GLM,), staticmethod(patch_glm)


install()
if not any(isinstance(f, _Glm) for f in sys.meta_path):
    sys.meta_path.insert(0, _Glm())
