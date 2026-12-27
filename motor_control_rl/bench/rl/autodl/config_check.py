"""verl 配置的离线（CPU）检查。

- check_resolved(cfg, table)：`--cfg job --resolve` 的结果逐键等于 launch 覆盖值，并满足 D1/D4/D5/D13 不变量。
  纯 Python（dict），不需要 verl，单测可跑。
- v6.2（M8）：check_resolved(cfg, table, sampling=True) 另外断言采样参数——训练 rollout 为 temperature 1.0、top_p 1、top_k −1、
  n 8，验证为贪心（val_kwargs.do_sample=false 且 temperature 0）；sampling_facts(cfg) 把解析后的取值按 run_config.json 的字段
  （rollout_sampling、val_temperature）取出来。launch 只在 R2_TASKSET=v6 时打开（v5 的检查与 run_config 逐字不变）。
- instantiate(cfg)：安装了 verl 时，在 CPU 上执行 verl 自己的 validate_config 与 dataclass 实例化
  （与 TaskRunner/worker 内的转换相同），并按 verl 的方式按路径加载 r2_batch reward manager。
- probe_keys()：对未加覆盖的 `--cfg job` 判断 launch 用到的每个键"存在"（V5：rollout.name 默认 ??? 也算存在）。
- probe_step_patch()：用真实 verl DataProto / RayPPOTrainer._get_gen_batch 走 pop→repeat→union，
  确认奖励批 meta_info 带 trainer 的 global_steps 且 GRPO 组按 interleave 连续（O4 行为探测）。
命令行：python -m rl.autodl.config_check --probe-keys | --probe-step-patch
"""
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT/'rl/autodl/reward/verl_adapter.py'


def select(cfg, key):
    node = cfg
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(key)
        node = node[part]
    return node


def has_key(cfg, key):
    parent, _, leaf = key.rpartition('.')
    try:
        node = select(cfg, parent) if parent else cfg
    except KeyError:
        return False
    return isinstance(node, dict) and leaf in node


def _same(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, float) or isinstance(actual, float):
        return isinstance(actual, (int, float)) and math.isclose(float(actual), float(expected), rel_tol=1e-12)
    return actual == expected


# ---------------- v6.2 M8：训练 rollout / 验证的采样参数 ----------------
# verl 0.6.1 的键名与用法（按源码核对；GPU 上的实际采样行为另由只读事实核对脚本与 P1 实测）：
#   训练 rollout：vllm_rollout_spmd.py:255-270 在引擎初始化时把 rollout 配置里"名字同时是 vLLM SamplingParams 属性"的键
#     （RolloutConfig 中即 temperature / top_k / top_p / n / ignore_eos）传给 SamplingParams，n 随后固定成 1（每题 n 个回答由
#     ray_trainer.py:1032 的 repeat 实现，取 actor_rollout_ref.rollout.n）；repetition_penalty 取 config.get(..., 1.0)，
#     RolloutConfig 没有这个字段，恒为 1.0。训练批的 meta_info 不带 do_sample（只有验证与 REMAX 基线会设），所以
#     rollout.do_sample 在 vLLM 路径里不起作用，训练恒为"按上述参数采样"。verl 直接把 SamplingParams 传给 LLM.generate，
#     模型目录 generation_config.json 里的缺省采样参数（Qwen3：top_k 20、top_p 0.8）不参与。
#   验证：ray_trainer.py:575 把 val_kwargs.do_sample 放进 meta_info；do_sample=false 时 vllm_rollout_spmd.py:354-361 强制
#     temperature 0、top_p 1.0、top_k −1、n 1（贪心）；do_sample=true 才会用 val_kwargs.temperature/top_k/top_p，且
#     verl/utils/config.py:192 要求那时 temperature > 0。所以"验证温度 0"要同时看 do_sample=false 与 temperature=0。
SAMPLING_KEYS = {'temperature': 'actor_rollout_ref.rollout.temperature', 'top_p': 'actor_rollout_ref.rollout.top_p',
                 'top_k': 'actor_rollout_ref.rollout.top_k', 'n': 'actor_rollout_ref.rollout.n'}
VAL_TEMPERATURE_KEY = 'actor_rollout_ref.rollout.val_kwargs.temperature'
VAL_DO_SAMPLE_KEY = 'actor_rollout_ref.rollout.val_kwargs.do_sample'
# 登记值（与验收端 rl.v6.settings.ROLLOUT_SAMPLING / VAL_TEMPERATURE 相同；rl/tests/test_v6_2_launch.py 有绑定用例）。
ROLLOUT_SAMPLING = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}
VAL_TEMPERATURE = 0
_INTEGER_SAMPLING = ('top_k', 'n')


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _plain(value):
    """记录用的数：整数值写成 int（0.0 → 0），否则 float。"""
    return int(value) if float(value).is_integer() else float(value)


def sampling_problems(cfg):
    """M8 的断言：解析后的配置与登记的采样参数逐项比较，返回问题列表（空 = 相符）。缺键、类型不对都算问题。"""
    problems = []
    for name, key in SAMPLING_KEYS.items():
        want = ROLLOUT_SAMPLING[name]
        if not has_key(cfg, key):
            problems.append(f'M8 训练 rollout 采样参数：缺键 {key}（登记值 {want}）')
            continue
        got = select(cfg, key)
        ok = _is_integer(got) if name in _INTEGER_SAMPLING else _is_number(got)
        if not ok or float(got) != float(want):
            problems.append(f'M8 训练 rollout 采样参数 {key}：解析后 {got!r} ≠ 登记值 {want!r}')
    if not has_key(cfg, VAL_TEMPERATURE_KEY):
        problems.append(f'M8 验证采样参数：缺键 {VAL_TEMPERATURE_KEY}（登记值 {VAL_TEMPERATURE}）')
    else:
        got = select(cfg, VAL_TEMPERATURE_KEY)
        if not _is_number(got) or float(got) != float(VAL_TEMPERATURE):
            problems.append(f'M8 验证采样参数 {VAL_TEMPERATURE_KEY}：解析后 {got!r} ≠ 登记值 {VAL_TEMPERATURE!r}')
    if not has_key(cfg, VAL_DO_SAMPLE_KEY) or select(cfg, VAL_DO_SAMPLE_KEY) is not False:
        got = select(cfg, VAL_DO_SAMPLE_KEY) if has_key(cfg, VAL_DO_SAMPLE_KEY) else '（缺键）'
        problems.append(f'M8 验证必须贪心：{VAL_DO_SAMPLE_KEY} 应为 false（verl 据此强制 temperature 0），解析后 {got!r}')
    return problems


def sampling_facts(cfg):
    """解析后配置里的采样参数（事实，写进 run_config.json）：{'rollout_sampling': {temperature, top_p, top_k, n}, 'val_temperature': x}。
    只取值、不判断是否等于登记值（判断在 sampling_problems / check_resolved(sampling=True)）；缺键或不是数则抛 ValueError。"""
    rollout = {}
    for name, key in SAMPLING_KEYS.items():
        if not has_key(cfg, key):
            raise ValueError(f'解析后的 verl 配置缺采样参数键 {key}')
        value = select(cfg, key)
        if not (_is_integer(value) if name in _INTEGER_SAMPLING else _is_number(value)):
            raise ValueError(f'解析后的 verl 配置 {key}={value!r} 不是{"整数" if name in _INTEGER_SAMPLING else "数"}')
        rollout[name] = int(value) if name in _INTEGER_SAMPLING else float(value)
    if not has_key(cfg, VAL_TEMPERATURE_KEY):
        raise ValueError(f'解析后的 verl 配置缺采样参数键 {VAL_TEMPERATURE_KEY}')
    value = select(cfg, VAL_TEMPERATURE_KEY)
    if not _is_number(value):
        raise ValueError(f'解析后的 verl 配置 {VAL_TEMPERATURE_KEY}={value!r} 不是数')
    return dict(rollout_sampling=rollout, val_temperature=_plain(value))


def check_resolved(cfg, table, sampling=False):
    """cfg: 解析后的 dict；table: launch.values() 的 {键: 值}。失败抛 ValueError（列出全部问题）。
    sampling=True（v6.2 M8，launch 在 R2_TASKSET=v6 时给）：另外断言采样参数等于登记值（sampling_problems）。"""
    problems = []
    for key, expected in table.items():
        try:
            actual = select(cfg, key)
        except KeyError:
            problems.append(f'缺键 {key}')
            continue
        if not _same(actual, expected):
            problems.append(f'{key}: 解析后 {actual!r} ≠ 覆盖值 {expected!r}')
    get = lambda k, default=None: select(cfg, k) if has_key(cfg, k) else default
    prompt, response = get('data.max_prompt_length'), get('data.max_response_length')
    invariants = {
        'D1 rollout.name=vllm': get('actor_rollout_ref.rollout.name') == 'vllm',
        'D1 rollout.mode=sync': get('actor_rollout_ref.rollout.mode') == 'sync',
        'D1 load_format=safetensors（layered_summon 的前提，fsdp_utils.py collect_lora_params）':
            get('actor_rollout_ref.rollout.load_format') == 'safetensors',
        'D1 layered_summon=true': get('actor_rollout_ref.rollout.layered_summon') is True,
        'D1 LoRA r64/α128 all-linear': (get('actor_rollout_ref.model.lora_rank'), get('actor_rollout_ref.model.lora_alpha'),
                                        get('actor_rollout_ref.model.target_modules')) in ((64, 128, 'all-linear'), (0, 128, 'all-linear')),
        'D1 TP 整除 GPU 数': isinstance(get('actor_rollout_ref.rollout.tensor_model_parallel_size'), int)
            and get('trainer.n_gpus_per_node', 0) % get('actor_rollout_ref.rollout.tensor_model_parallel_size') == 0,
        'D4 长度 3584/1024 或显式覆盖且 >0': isinstance(prompt, int) and isinstance(response, int) and prompt > 0 and response > 0,
        'D5 model/actor use_remove_padding=true': get('actor_rollout_ref.model.use_remove_padding') is True
            and get('actor_rollout_ref.actor.use_remove_padding') is True,
        'D5 actor/rollout 动态批': get('actor_rollout_ref.actor.use_dynamic_bsz') is True
            and get('actor_rollout_ref.rollout.log_prob_use_dynamic_bsz') is True,
        'D5 动态批上限放得下单条序列': all(isinstance(get(k), int) and get(k) >= (prompt or 0) + (response or 0) for k in (
            'actor_rollout_ref.actor.ppo_max_token_len_per_gpu', 'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu')),
        'D5 无 KL（v6.4 A1-b：C-lo-KL 恰为登记的 KL 损失）': kl_ok(get),
        'D5 同步判分（异步留待后续）': get('reward_model.launch_reward_fn_async') is False,
        'D13 data.seed 为整数且 shuffle': isinstance(get('data.seed'), int) and not isinstance(get('data.seed'), bool)
            and get('data.shuffle') is True,
        '禁重排 balance_batch=false': get('trainer.balance_batch') is False,
        'GRPO': get('algorithm.adv_estimator') == 'grpo',
        'r2_batch 奖励': get('reward_model.reward_manager') == 'r2_batch',
        '保存/验证频率为正': all(isinstance(get(k), int) and get(k) > 0 for k in ('trainer.save_freq', 'trainer.test_freq')),
        'D12 全程落盘 rollout 与验证生成（运行目录内）': isinstance(get('trainer.default_local_dir'), str)
            and get('trainer.rollout_data_dir') == get('trainer.default_local_dir').rsplit('/', 1)[0] + '/rollouts'
            and get('trainer.validation_data_dir') == get('trainer.default_local_dir').rsplit('/', 1)[0] + '/validation',
        'D12 file logger（逐步指标落盘）': isinstance(get('trainer.logger'), list) and 'file' in get('trainer.logger'),
        'F3 calculate_log_probs=true（全程监测 LoRA 同步，training/rollout_probs_diff_*）':
            get('actor_rollout_ref.rollout.calculate_log_probs') is True,
        'F3 rollout_correction 全关：calculate_log_probs 只做监测、不改损失（rollout_is/rs/veto=null，bypass_mode=false）':
            all(get('algorithm.rollout_correction.'+k) in (None, False) for k in
                ('rollout_is', 'rollout_rs', 'rollout_token_veto_threshold', 'bypass_mode', 'use_policy_gradient')),
        'D6/F1 每个运行目录保留 1 或 2 个检查点（R2_KEEP_CKPTS）': get('trainer.max_actor_ckpt_to_keep') in (1, 2),
    }
    problems += ['不变量失败：'+name for name, ok in invariants.items() if not ok]
    if sampling:
        problems += ['不变量失败：'+text for text in sampling_problems(cfg)]
    if problems:
        raise ValueError('verl 配置检查失败：\n  '+'\n  '.join(problems))
    return True


def kl_ok(get):
    """D5：v6.3 的四个条件不加 KL；v6.4 A1-b 的 C-lo-KL（trainer.experiment_name 以 C-lo-KL- 开头）必须恰为登记的 β 与估计式。
    两种情形都不许 KL 进奖励（algorithm.use_kl_in_reward=False）。"""
    from rl.v6.settings import A1_KL_CONDITION, A1_KL_COEF, A1_KL_TYPE
    if get('algorithm.use_kl_in_reward') is not False:
        return False
    if str(get('trainer.experiment_name', '')).startswith(A1_KL_CONDITION + '-'):
        return (get('actor_rollout_ref.actor.use_kl_loss') is True and get('actor_rollout_ref.actor.kl_loss_coef') == A1_KL_COEF
                and get('actor_rollout_ref.actor.kl_loss_type') == A1_KL_TYPE)
    return get('actor_rollout_ref.actor.use_kl_loss') is False


def load_adapter_like_verl(config):
    """与 verl/trainer/ppo/reward.py:get_custom_reward_fn 相同：模块名 custom_module、按文件路径执行。"""
    from verl.trainer.ppo.reward import get_custom_reward_fn
    return get_custom_reward_fn(config)


def instantiate(cfg, model=True):
    """在 CPU 上执行 verl 的配置实例化；未安装 verl 时返回 None（本容器），已安装则任何失败都抛出。"""
    try:
        import verl  # noqa: F401
    except ImportError:
        return None
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass, validate_config
    from verl.trainer.ppo.utils import need_critic
    from verl.workers.config import RolloutConfig, HFModelConfig
    config = OmegaConf.create(cfg)
    use_ref = bool(config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss)
    validate_config(config=config, use_reference_policy=use_ref, use_critic=need_critic(config))
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert isinstance(rollout, RolloutConfig) and rollout.name == 'vllm' and rollout.layered_summon
    omega_conf_to_dataclass(config.algorithm)
    if model:  # 读取本地模型目录的 config/tokenizer/generation_config（CPU，需模型已下载）
        hf = omega_conf_to_dataclass(config.actor_rollout_ref.model, dataclass_type=HFModelConfig)
        need = config.data.max_prompt_length + config.data.max_response_length
        assert hf.hf_config.max_position_embeddings >= need, 'vLLM 断言 max_position_embeddings ≥ prompt+response'
    load_adapter_like_verl(config)
    from verl.workers.reward_manager import get_reward_manager_cls
    get_reward_manager_cls(config.reward_model.reward_manager)
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    if not getattr(RayPPOTrainer._get_gen_batch, '_r2_global_steps_patch', False):
        raise RuntimeError('加载 r2_batch 后 global_steps 补丁未生效')
    if not getattr(RayPPOTrainer._save_checkpoint, '_r2_checkpoint_rotation_patch', False):
        raise RuntimeError('加载 r2_batch 后检查点轮换补丁（D6）未生效')
    from verl.utils.tracking import FileLogger
    if not getattr(FileLogger.log, '_r2_file_logger_flush_patch', False):
        raise RuntimeError('加载 r2_batch 后指标落盘补丁（V94）未生效')
    probe_lora_collect()
    return True


LORA_PROBE_KEYS = 4      # 探测模型每层 2 个目标线性层 × (lora_A, lora_B)


def probe_lora_collect():
    """LoRA 取数探测（v6.1，V95；CPU，约 1 秒）。verl 0.6.1 在 layered_summon=true 时逐层取 LoRA 张量：
    get_peft_model_state_dict(peft_model, state_dict=<该层的 state_dict>)（verl/utils/fsdp_utils.py:598，FSDP1 下键带
    `_fsdp_wrapped_module.` 前缀）。peft ≥ 0.21 对这种子 state_dict 返回空字典——同步到 vLLM 的 LoRA 张量数为 0、导出的
    adapter_model.safetensors 只有 16 字节，训练照常"跑完"但采样端始终是基座（2026-12-10 AutoDL 实测 peft 0.22.0；
    0.17.1/0.18.1/0.19.1/0.20.0 正常，0.21.0/0.22.0 为空）。这里用同样的调用方式在一个两层小模型上实测，取不到即报错。"""
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.utils.save_and_load import get_peft_model_state_dict
    import peft

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8)
            self.v_proj = torch.nn.Linear(8, 8)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block(), Block()])

    model = get_peft_model(Tiny(), LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], bias='none'))
    layer_state = model.base_model.model.layers[0].state_dict()
    plain = get_peft_model_state_dict(model, state_dict=layer_state)
    wrapped = get_peft_model_state_dict(model, state_dict={'_fsdp_wrapped_module.' + k: v for k, v in layer_state.items()})
    if len(plain) != LORA_PROBE_KEYS or len(wrapped) != LORA_PROBE_KEYS:
        raise RuntimeError(f'LoRA 取数探测失败（V95）：逐层 get_peft_model_state_dict 取到 {len(plain)}/{len(wrapped)} 个张量，应为 '
                           f'{LORA_PROBE_KEYS}；peft {peft.__version__} 与 verl 0.6.1 的 layered_summon 不兼容（已验证可用：0.17–0.20），'
                           '继续训练会得到空 adapter')
    print(f'LoRA 取数探测 PASS：peft {peft.__version__}，逐层取到 {len(plain)} 个张量')
    return len(plain)


def probe_keys(table=None):
    """V5：判"键存在"而不是"有值"。table 默认用占位环境构造 launch.values()。"""
    import yaml
    from rl.autodl import launch
    if table is None:
        env = dict(R2_DATA_DIR='/nonexistent', R2_RUN_DIR='/nonexistent')
        hw = dict(gpus=4, low_memory=False)
        table = launch.values(env, hw)
    out = subprocess.run([sys.executable, '-m', 'verl.trainer.main_ppo', '--cfg', 'job'], check=True, text=True,
                         stdout=subprocess.PIPE).stdout
    cfg = yaml.safe_load(out)
    missing = [k for k in table if not has_key(cfg, k)]
    if missing:
        raise ValueError('安装的 verl 缺少配置键：'+', '.join(missing))
    print(f'{len(table)} 个覆盖键在安装的 verl 配置中全部存在（rollout.name 默认 {select(cfg, "actor_rollout_ref.rollout.name")!r}）')
    from rl.v6.settings import active
    if active():
        # v6.2 M8：launch 不覆盖、但启动前要断言的采样参数键也必须存在；这里只报缺省值（n 由 launch 覆盖成 8，取值断言在
        # `run_condition.sh --check` / launch 的 check_resolved(sampling=True)）。
        keys = [*SAMPLING_KEYS.values(), VAL_TEMPERATURE_KEY, VAL_DO_SAMPLE_KEY]
        missing = [k for k in keys if not has_key(cfg, k)]
        if missing:
            raise ValueError('安装的 verl 缺少采样参数键（v6.2 M8）：'+', '.join(missing))
        print('v6.2 M8 采样参数键全部存在，未覆盖时的缺省值：' + ', '.join(f'{k.rsplit("rollout.", 1)[1]}={select(cfg, k)!r}' for k in keys))
    return True


def probe_step_patch(steps=7, n=3, prompts=4):
    """需要 torch+verl（CPU 即可）。返回奖励批的 meta_info。"""
    import numpy as np
    import torch
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.trainer.ppo.reward import get_custom_reward_fn
    get_custom_reward_fn({'custom_reward_function': {'path': str(ADAPTER), 'name': 'compute_score_batch'}})
    trainer = object.__new__(RayPPOTrainer)
    trainer.global_steps = steps
    trainer.async_rollout_mode = False
    batch = DataProto.from_single_dict({
        'input_ids': torch.zeros(prompts, 5, dtype=torch.long), 'attention_mask': torch.ones(prompts, 5, dtype=torch.long),
        'position_ids': torch.arange(5).repeat(prompts, 1),
        'data_source': np.array(['F-TUN']*prompts, dtype=object),
        'reward_model': np.array([{'ground_truth': str(i)} for i in range(prompts)], dtype=object),
        'extra_info': np.array([{'split': 'train'} for _ in range(prompts)], dtype=object)})
    batch.non_tensor_batch['uid'] = np.array([f'u{i}' for i in range(prompts)], dtype=object)
    # 与 ray_trainer.py:1027-1077 相同的顺序（rollout 输出不带 meta，只带 timing）
    gen = trainer._get_gen_batch(batch)
    gen.meta_info['global_steps'] = trainer.global_steps
    out = gen.repeat(repeat_times=n, interleave=True)
    output = DataProto.from_single_dict({'responses': torch.ones(prompts*n, 2, dtype=torch.long)}, meta_info={'timing': {}})
    output.meta_info.pop('timing', None)
    rewarded = batch.repeat(repeat_times=n, interleave=True).union(output)
    assert rewarded.meta_info.get('global_steps') == steps, rewarded.meta_info
    uids = list(rewarded.non_tensor_batch['uid'])
    assert uids == [f'u{i}' for i in range(prompts) for _ in range(n)], uids
    # 验证路径（ray_trainer.py:570-605）：test_batch 的 meta 经补丁带步数
    trainer.global_steps = 0
    test = DataProto.from_single_dict({k: v.clone() for k, v in [('input_ids', torch.zeros(2, 5, dtype=torch.long)),
        ('attention_mask', torch.ones(2, 5, dtype=torch.long)), ('position_ids', torch.arange(5).repeat(2, 1))]})
    trainer._get_gen_batch(test)
    assert test.meta_info.get('global_steps') == 0
    print(f'global_steps 行为探测 PASS：奖励批 meta_info={dict(rewarded.meta_info)}，uid interleave 连续')
    return dict(rewarded.meta_info)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    os.chdir(ROOT)
    if '--probe-keys' in argv:
        probe_keys()
    if '--probe-step-patch' in argv:
        probe_step_patch()
    if '--probe-lora-collect' in argv:
        probe_lora_collect()
    if not {'--probe-keys', '--probe-step-patch', '--probe-lora-collect'} & set(argv):
        print(__doc__)
        return 2


if __name__ == '__main__':
    sys.exit(main())
