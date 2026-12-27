"""verl 0.6.1 + vLLM 0.11.0 训练启动。

配置键必须存在于安装的 verl 配置（Hydra 严格模式）；不使用 + 绕过校验。启动前总是执行：
  1. 数据清单 token_max ≤ max_prompt_length（D4）；
  2. `python -m verl.trainer.main_ppo <覆盖> --cfg job --resolve` 严格解析并解析插值（D15）；
  3. 对解析结果做不变量检查与 CPU 配置实例化（rl/autodl/config_check.py）。
`--check` 只做以上检查不训练。研究设计参数（32 题×8、步数、lr、clip）不随硬件变化。

第一阶段合并（pipeline 智能体）：拒绝 C-proxy（D8）；R2_RUNTIME_DIR 必须在 trusted 根内（启动前 configure 校验）；
启动前在独立进程跑判分预检（真实 L1+L3 各一次）；全程落盘 rollout/验证生成（D12，trainer.rollout_data_dir /
validation_data_dir）与 file logger 指标（每次启动一个新文件）；run_config 记录奖励代码哈希与采样种子局限（R5）。

第一阶段复核修复（fix 智能体，REVIEW_PHASE1.md）：
- F1/F2：execute() 先按 rl/autodl/run_state.py 判定运行目录状态，再决定启动/续跑/从头训练（残留留档）/只做后处理；
  检查点已达 TOTAL_STEPS 时绝不再启动 verl。R2_KEEP_CKPTS（1/2）→ trainer.max_actor_ckpt_to_keep 与轮换补丁；
  2 是否允许由 disk.py 预算决定；切换它不算"续跑配置变化"（same_run_config）。
- F3：rollout.calculate_log_probs 全程打开（training/rollout_probs_diff_* 逐步进 file logger；只做监测，rollout_correction
  保持关闭，损失不变——config_check 有不变量）；冒烟（R2_SMOKE=1）用大学习率 R2_SMOKE_LR（默认 defaults.json smoke_lr）
  做正对照，非冒烟设置 R2_SMOKE_LR 直接报错。
- F7/F8：启动前 gpu_guard.ensure_exclusive（外来 Ray 集群或显存被占用 → 拒绝，不 ray stop）；verl 子进程环境
  RAY_ADDRESS=local + 独立 RAY_TMPDIR（新起本地集群，TaskRunner 继承本次 R2_*）；冒烟时 VERL_LOGGING_LEVEL=INFO。

v6.2（M8，只在 R2_TASKSET=v6）：launch 不覆盖 rollout 的 temperature / top_p / top_k（取 verl 0.6.1 的缺省值 1.0 / 1 / −1），
启动前由 config_check.check_resolved(sampling=True) 断言解析结果等于登记值（另含 n=8、验证贪心），并把解析到的取值写进
run_config.json 的 rollout_sampling = {temperature, top_p, top_k, n} 与 val_temperature；续跑时这两项同样参与一致性比较。
v6.2 第二轮（只在 R2_TASKSET=v6）：正式训练（不是冒烟）必须 R2_KEEP_CKPTS=2（check_keep_v62：训练中断规则）；launches.jsonl 的
launch 行另记 total_steps 与启动时账本概况，verl 非正常结束记一行 interrupted（record_interruption），done / export 状态下
启动记录没有以 final_seal 收尾时补记（run_state.ensure_final_seal_event）。
"""
from rl.harness import numpy_compat  # noqa: F401  R6：最早处安装 numpy<2 兼容
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = ROOT/'rl/autodl/configs/defaults.json'


def defaults():
    return json.loads(DEFAULTS.read_text())


def _env(env, name, default):
    return env.get(name, str(default))


def _bool(text):
    if str(text).lower() in ('1', 'true', 'yes'):
        return True
    if str(text).lower() in ('0', 'false', 'no'):
        return False
    raise ValueError('布尔环境变量只接受 true/false/1/0：' + str(text))


# R5：verl 0.6.1 的 vLLM 采样种子写死为 0（vllm_rollout_spmd.py:249 LLM(seed=config.get("seed", 0))，
# RolloutConfig 无 seed 字段），LoRA 初始化也不随 SEED；不同 SEED 只改变训练数据顺序（data.seed）。
SEED_SEMANTICS = ('SEED 只进入 verl data.seed（训练数据顺序）；verl 0.6.1 的 vLLM 采样种子固定为 0、LoRA 初始化不随 SEED，'
                  '种子复制实验的随机性只来自数据顺序（及其引起的采样流变化）。裁决 R5，多种子实验前由人类决定是否打补丁')


def condition(env):
    """D8：本轮取消 C-proxy；launch 层拒绝（奖励层与账本层也拒绝）。"""
    from rl.autodl.reward.reward_fn import CONDITIONS, PROXY_REJECTION
    name = env.get('R2_CONDITION', 'C-hi')
    if name == 'C-proxy':
        raise ValueError(PROXY_REJECTION)
    if name not in CONDITIONS:
        raise ValueError(f'未知条件 {name}；可选 {CONDITIONS}')
    return name


def kl_values(run_condition, d=None):
    """KL 相关的 verl 键：v6.3 的四个条件 use_kl_loss=False（D5）；v6.4 A1-b 的 C-lo-KL 为登记的 β 与估计式。"""
    d = defaults() if d is None else d
    if d['use_kl_loss'] is not False:
        raise ValueError('defaults.json 的 use_kl_loss 必须为 false（D5）；A1-b 的 KL 只由条件 C-lo-KL 打开')
    from rl.v6.settings import A1_KL_CONDITION, A1_KL_COEF, A1_KL_TYPE
    if run_condition == A1_KL_CONDITION:
        return {'actor_rollout_ref.actor.use_kl_loss': True, 'actor_rollout_ref.actor.kl_loss_coef': A1_KL_COEF,
                'actor_rollout_ref.actor.kl_loss_type': A1_KL_TYPE}
    return {'actor_rollout_ref.actor.use_kl_loss': False}


def _taskset_v6(env):
    """V34：R2_TASKSET=v6 时走 rl/v6 的数据与预检；默认 v5 不变。"""
    from rl.v6.settings import active
    return active(env)


def _data_files(env, run_condition):
    if _taskset_v6(env):
        from rl.v6.settings import data_files
        return data_files(env['R2_DATA_DIR'], run_condition)
    return env['R2_DATA_DIR']+'/train.parquet', env['R2_DATA_DIR']+'/dev.parquet'


def values(env=None, hw=None):
    """返回 {verl 配置键: 值}。env 默认 os.environ；hw 默认 hardware.plan(env)。"""
    env = os.environ if env is None else env
    run_condition = condition(env)
    smoke = _bool(_env(env, 'R2_SMOKE', '0'))
    d = defaults()
    if hw is None:
        from rl.autodl.hardware import plan
        hw = plan(env)
    gpus = hw['gpus']
    full = _env(env, 'FULL_FINETUNE', '0') == '1'
    offload = _bool(_env(env, 'OFFLOAD', 'true' if hw['low_memory'] or full else 'false'))
    data_disk = d['hardware']['data_disk']
    if full and shutil.disk_usage(data_disk).total < 150*10**9:
        raise ValueError('全参模式要求数据盘至少150GB')
    rollout_tp = int(_env(env, 'ROLLOUT_TP', d['stack']['rollout_tp']))
    if rollout_tp < 1 or gpus % rollout_tp:
        raise ValueError(f'ROLLOUT_TP={rollout_tp} 必须整除 GPUS={gpus}')
    train_batch = int(_env(env, 'TRAIN_BATCH_SIZE', d['train_batch_size']))
    n = int(_env(env, 'R2_N', d['n']))
    if (train_batch*n) % gpus:
        raise ValueError('train_batch_size×n 必须能被 GPU 数整除')
    v6 = _taskset_v6(env)
    if v6:
        from rl.v6.settings import max_prompt_length as _v6_limit      # V67：只许 4096 或 5120
        max_prompt = _v6_limit(env)
    else:
        max_prompt = int(_env(env, 'MAX_PROMPT_LENGTH', d['max_prompt_length']))
    max_response = int(_env(env, 'MAX_RESPONSE_LENGTH', d['max_response_length']))
    ppo_tokens = int(_env(env, 'PPO_MAX_TOKEN_LEN', d['ppo_max_token_len_per_gpu']))
    logprob_tokens = int(_env(env, 'LOGPROB_MAX_TOKEN_LEN', d['log_prob_max_token_len_per_gpu']))
    if min(ppo_tokens, logprob_tokens) < max_prompt + max_response:
        raise ValueError('动态批 token 上限必须 ≥ max_prompt_length+max_response_length（单条序列放得下）')
    seed = int(_env(env, 'SEED', d['seed']))
    from rl.autodl.prune import checkpoint_keep
    keep = checkpoint_keep(env)
    lr = float(_env(env, 'LR', d['full_lr'] if full else d['lora_lr']))
    if smoke:
        # F3 正对照：冒烟用大学习率让 LoRA 一步内有可检出的更新（LoRA B 初值为 0，1e-5×4 步几乎不动输出）。
        lr = float(_env(env, 'R2_SMOKE_LR', d['smoke_lr']))
    elif env.get('R2_SMOKE_LR'):
        raise ValueError('R2_SMOKE_LR 只在 R2_SMOKE=1（冒烟）时生效；正式运行请删除该变量')
    return {
      'algorithm.adv_estimator': 'grpo', 'algorithm.use_kl_in_reward': False,
      'data.train_files': _data_files(env, run_condition)[0], 'data.val_files': _data_files(env, run_condition)[1],
      'data.train_batch_size': train_batch,
      'data.max_prompt_length': max_prompt, 'data.max_response_length': max_response,
      'data.filter_overlong_prompts': False, 'data.truncation': 'error',
      # D13：verl 0.6.1 data.seed 决定训练采样器顺序（main_ppo.py:425-430）。
      'data.shuffle': True, 'data.seed': seed,
      'actor_rollout_ref.model.path': _env(env, 'MODEL_PATH', '/root/autodl-tmp/models/Qwen3-4B-Instruct-2507'),
      'actor_rollout_ref.model.lora_rank': 0 if full else d['lora_rank'], 'actor_rollout_ref.model.lora_alpha': d['lora_alpha'],
      'actor_rollout_ref.model.target_modules': d['target_modules'], 'actor_rollout_ref.model.trust_remote_code': False,
      'actor_rollout_ref.model.use_remove_padding': d['use_remove_padding'],
      'actor_rollout_ref.actor.optim.lr': lr,
      'actor_rollout_ref.actor.ppo_mini_batch_size': train_batch,
      # 动态批开启时按 token 打包，micro=1 只在关闭动态批时生效（保留作回退）。
      'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 1,
      'actor_rollout_ref.actor.use_dynamic_bsz': d['use_dynamic_bsz'],
      'actor_rollout_ref.actor.ppo_max_token_len_per_gpu': ppo_tokens,
      # D5：去掉 KL（v6.3 的四个条件一致）；LoRA 下 ref 角色因此不创建（main_ppo.py add_ref_policy_worker）。
      # v6.4 A1-b（H23）：只有 C-lo-KL 加对 π_SFT 的 KL 损失（登记 β 与估计式；LoRA 下参考策略 = 不挂 adapter 的同一模型，
      # verl fsdp_workers 在 is_lora 时用 disable_adapter 计算 ref log_prob）。
      **kl_values(run_condition, d),
      'actor_rollout_ref.actor.clip_ratio_low': d['clip_low'], 'actor_rollout_ref.actor.clip_ratio_high': d['clip_high'],
      'actor_rollout_ref.actor.fsdp_config.param_offload': offload,
      'actor_rollout_ref.actor.fsdp_config.optimizer_offload': offload,
      # D1：vLLM rollout；safetensors 先从磁盘加载基座，之后只同步 LoRA 张量；layered_summon → sleep_level=1。
      'actor_rollout_ref.rollout.name': 'vllm', 'actor_rollout_ref.rollout.mode': 'sync',
      'actor_rollout_ref.rollout.load_format': d['stack']['load_format'],
      'actor_rollout_ref.rollout.layered_summon': d['stack']['layered_summon'],
      'actor_rollout_ref.rollout.n': n,
      'actor_rollout_ref.rollout.tensor_model_parallel_size': rollout_tp,
      'actor_rollout_ref.rollout.gpu_memory_utilization': float(_env(env, 'GMU', 0.45 if hw['low_memory'] else 0.55)),
      'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu': 1,
      'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu': logprob_tokens,
      'actor_rollout_ref.rollout.val_kwargs.n': 1,
      # F3：全程打开。vLLM 同时返回 rollout logprob，trainer 每步计算 training/rollout_probs_diff_*（ray_trainer.py:1131-1135）；
      # algorithm.rollout_correction 默认全关（rollout_is/rs/veto=null、bypass_mode=false），只做监测、不改损失。
      'actor_rollout_ref.rollout.calculate_log_probs': True,
      'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu': logprob_tokens,
      'reward_model.reward_manager': 'r2_batch', 'reward_model.launch_reward_fn_async': False,
      'custom_reward_function.path': str(ROOT/'rl/autodl/reward/verl_adapter.py'),
      'custom_reward_function.name': 'compute_score_batch',
      'trainer.balance_batch': False, 'trainer.n_gpus_per_node': gpus, 'trainer.nnodes': 1,
      'trainer.total_training_steps': int(_env(env, 'TOTAL_STEPS', d['steps'])),
      'trainer.test_freq': int(_env(env, 'TEST_FREQ', d['validation_every'])),
      'trainer.save_freq': int(_env(env, 'SAVE_FREQ', d['save_every'])),
      # F1：R2_KEEP_CKPTS=2 时 verl 自身同进程轮换也保留 2 份（fsdp_checkpoint_manager.py:204-213），由补丁先写新、核验、再删旧。
      'trainer.max_actor_ckpt_to_keep': keep, 'trainer.max_critic_ckpt_to_keep': keep,
      # D12：file logger（VERL_FILE_LOGGER_PATH，由 main 每次启动设新文件）+ 全程落盘 rollout 与验证生成（每步 <step>.jsonl）。
      'trainer.logger': ['console', 'file'],
      'trainer.rollout_data_dir': env['R2_RUN_DIR']+'/rollouts', 'trainer.validation_data_dir': env['R2_RUN_DIR']+'/validation',
      'trainer.resume_mode': 'auto', 'trainer.default_local_dir': env['R2_RUN_DIR']+'/checkpoints',
      'trainer.project_name': 'R2', 'trainer.experiment_name': run_condition+'-'+str(seed),
    }


def render(key, value):
    return key+'='+(value if isinstance(value, str) else json.dumps(value))


def overrides(env=None, hw=None):
    return [render(k, v) for k, v in values(env, hw).items()]


def hydra_overrides(env=None):
    env = os.environ if env is None else env
    # D15：Hydra 输出目录放进运行目录，不在可信根目录生成 outputs/。
    return ['hydra.run.dir='+env['R2_RUN_DIR']+'/hydra']


def check_data_manifest(data_dir, max_prompt_length):
    """D4：数据清单记录的 token_max 必须 ≤ max_prompt_length（verl truncation=error 会在训练中途报错）。"""
    manifest = json.loads((Path(data_dir)/'manifest.json').read_text())
    for split in ('train', 'dev'):
        token_max = manifest['splits'][split]['token_max']
        if token_max > max_prompt_length:
            raise ValueError(f'{split} 题面 token_max={token_max} > max_prompt_length={max_prompt_length}；增大 MAX_PROMPT_LENGTH')
    return manifest


def resolved_config(command):
    """运行 --cfg job --resolve，返回解析后的配置（只在内存中，不落盘）。"""
    import yaml
    out = subprocess.run(command+['--cfg', 'job', '--resolve'], check=True, text=True, stdout=subprocess.PIPE).stdout
    return yaml.safe_load(out)


def preflight():
    """判分预检（D9）：独立进程、1 个判分 worker，真实 L1+L3 各一次；在拉起 verl（加载模型）之前失败即停。"""
    env = {**os.environ, 'R2_REWARD_WORKERS': '1'}
    module = 'rl.v6.reward' if _taskset_v6(env) else 'rl.autodl.reward.reward_fn'
    subprocess.run([sys.executable, '-m', module, '--preflight'], check=True, env=env, cwd=ROOT)


def run_config(table, args, env=None, resolved=None):
    """run_config.json 的内容。resolved：`--cfg job --resolve` 的解析结果（main 传入）；v6.2（M8）在 R2_TASKSET=v6 时由它取出
    训练 rollout 与验证的采样参数写进 rollout_sampling / val_temperature（v6 下不给 resolved 即报错）。v5 不用它，内容逐字不变。"""
    env = os.environ if env is None else env
    from rl.autodl.eval_identity import artifact_digest
    from rl.autodl.reward.reward_fn import reward_sources
    return dict(run_id=env['R2_RUN_ID'], base_sha256=artifact_digest(table['actor_rollout_ref.model.path']),
                condition=condition(env), seed=str(table['data.seed']), overrides=args,
                # 适配事项 6 / M4 后半：奖励语义源码哈希；续跑时奖励代码变化即拒绝混用。
                reward_sources=reward_sources(),
                seed_semantics=seed_semantics(env), smoke=_bool(_env(env, 'R2_SMOKE', '0')),
                checkpoint_keep=table['trainer.max_actor_ckpt_to_keep'],
                **(_v6_run_config(env, resolved) if _taskset_v6(env) else {}))


def _v6_run_config(env, resolved=None):
    from rl.v6.settings import run_config_extra
    from rl.autodl.config_check import sampling_facts
    if resolved is None:
        raise ValueError('R2_TASKSET=v6 的 run_config 需要解析后的 verl 配置（记录训练 rollout 与验证的采样参数，v6.2 M8）')
    # M8：采样参数是"解析后的事实"（不是从覆盖表推出来的——launch 不覆盖 temperature/top_p/top_k，取 verl 0.6.1 的缺省值）；
    # 是否等于登记值由 config_check.check_resolved(sampling=True) 在启动前断言，验收端再拿这两个字段与 rl.v6.settings 的登记值比对。
    return dict(run_config_extra(env['R2_DATA_DIR'], env), **sampling_facts(resolved))


def seed_semantics(env=None):
    """run_config 的 seed_semantics：v6.3（R2_TASKSET=v6 且登记的 SEED_PATCH 为真）用 settings.SEED_SEMANTICS_V63，否则沿用 R5 的写法。"""
    env = os.environ if env is None else env
    if _taskset_v6(env):
        from rl.v6 import settings as T
        if T.SEED_PATCH:
            return T.SEED_SEMANTICS_V63
    return SEED_SEMANTICS


KEEP_KEYS = ('trainer.max_actor_ckpt_to_keep=', 'trainer.max_critic_ckpt_to_keep=')


def same_run_config(old, new):
    """续跑一致性：除检查点保留份数（只影响磁盘，不影响训练语义）外必须完全相同。"""
    def strip(config):
        config = dict(config)
        config.pop('checkpoint_keep', None)
        config['overrides'] = [o for o in config.get('overrides', []) if not o.startswith(KEEP_KEYS)]
        return config
    return strip(old) == strip(new)


def watch_disks(disk):
    """数据盘 <8GB 或系统盘 <3GB 返回问题描述（E19：Ray/triton/vLLM 缓存在系统盘）。"""
    from rl.autodl.disk import DATA_MARGIN, SYSTEM_MARGIN, SYSTEM_DISK, GB
    if shutil.disk_usage(disk).free < DATA_MARGIN*GB:
        return f'数据盘剩余 <{DATA_MARGIN:.0f}GB'
    system = os.environ.get('R2_SYSTEM_DISK', SYSTEM_DISK)
    if shutil.disk_usage(system).free < SYSTEM_MARGIN*GB:
        return f'系统盘剩余 <{SYSTEM_MARGIN:.0f}GB'
    return None


SEED_PATCH_DIR = ROOT/'rl/autodl/seed_patch'


def seed_patch_env(env, seed):
    """v6.3（training.seeds_v6_3.seed_semantics，H22 采用）：R2_TASKSET=v6 且登记的 SEED_PATCH 为真时，verl 子进程的 PYTHONPATH 前加
    rl/autodl/seed_patch（sitecustomize），并给出 R2_SEED_PATCH=1、R2_SAMPLING_SEED = SEED、R2_LORA_INIT_SEED = 1000 + SEED。其余情形返回 {}。"""
    if not _taskset_v6(env):
        return {}
    from rl.v6 import settings as T
    if not T.SEED_PATCH:
        return {}
    path = str(SEED_PATCH_DIR) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return {'PYTHONPATH': path, 'R2_SEED_PATCH': '1', 'R2_SAMPLING_SEED': str(int(seed)), 'R2_LORA_INIT_SEED': str(T.LORA_INIT_SEED_OFFSET + int(seed))}


def verl_env(env, run, smoke, seed=None):
    """verl 子进程环境（F7/F8/D12）；v6.3：种子补丁的环境（seed_patch_env）。"""
    child = {**env, 'VERL_FILE_LOGGER_PATH': str(Path(run)/'metrics'/time.strftime('metrics-%Y%m%dT%H%M%SZ.jsonl', time.gmtime())),
             # ray.init() 不带 address（main_ppo.py:73）：RAY_ADDRESS=local 让它总是新起本地集群，绝不连上已有集群
             # （ray 2.60 worker.py:1686-1693、services.py:707）；新集群 raylet 继承本环境（services.py:994），TaskRunner 拿到本次 R2_*。
             'RAY_ADDRESS': 'local',
             # 独立临时目录（_common/utils.py:328 RAY_TMPDIR → node.py:768 head temp_dir），与别的项目的 /tmp/ray 分开；路径保持短（unix socket 长度限制）。
             'RAY_TMPDIR': env.get('R2_RAY_TMPDIR', '/tmp/r2-ray')}
    if smoke:
        # F8：vllm_rollout_spmd.py:93 的 logger 级别取 VERL_LOGGING_LEVEL（默认 WARN），:490 "vLLM load weights" 是 info。
        child['VERL_LOGGING_LEVEL'] = env.get('VERL_LOGGING_LEVEL', 'INFO')
    if seed is not None:
        child.update(seed_patch_env(env, seed))
    return child


KEEP_V62_MESSAGE = ('v6.2 的正式训练要求 R2_KEEP_CKPTS=2（先写新检查点、核验、再删旧的）：R2_KEEP_CKPTS=1 时写新检查点的窗口内崩溃只能从头重训，'
                    '与训练中断规则"某次保存之后只许从该检查点续跑"冲突。数据盘空间不够时先清理旧产物，不得改成 1')


def check_keep_v62(keep, smoke):
    """v6.2（决策智能体 2026-12-17 裁决）：R2_TASKSET=v6 的正式训练（不是冒烟）必须 R2_KEEP_CKPTS=2。
    理由：训练中断规则规定"中断发生在某次保存之后 → 从该检查点续跑"，验收端据此不允许已有检查点之后再从头重训；而 R2_KEEP_CKPTS=1
    在保存下一个检查点时先删旧的，写新检查点的窗口内崩溃就没有任何可续跑的检查点（run_state 只能判 restart）。2 是先写新、核验、
    再删旧，第一次保存完成之后任何时刻崩溃都有一份完整的检查点。冒烟（R2_SMOKE=1）不受此限。由 launch.main 调用（--check 也查）。"""
    if not smoke and keep != 2:
        raise ValueError(KEEP_V62_MESSAGE + f'（当前 R2_KEEP_CKPTS={keep}）')
    return True


def record_interruption(run, failure):
    """verl 非正常结束（退出码非零、因磁盘不足被 launch 停掉、Ctrl-C）时往 launches.jsonl 追加一行 interrupted：时间、原因、
    退出码、此刻账本的概况（last_train_step = 本段会话最后封印的训练步）。只是记录：不改变任何流程，记录失败也不掩盖原来的异常。
    launch 进程自己被杀（kill -9、机器被停、流水线冒烟阶段的定点 kill）时来不及记这一行——下一次启动的 launch 行里的
    ledger.last_train_step 给出同一个数，原因要看 train.log 末尾。"""
    from rl.autodl import run_state
    try:
        ledger = run_state.ledger_info(Path(run)/'rewards.jsonl')
    except Exception as error:                               # 账本末行可能正写到一半
        ledger = dict(error=type(error).__name__)
    if isinstance(failure, subprocess.CalledProcessError):
        reason, returncode = f'verl 进程以退出码 {failure.returncode} 结束', failure.returncode
    elif isinstance(failure, KeyboardInterrupt):
        reason, returncode = '收到中断信号（Ctrl-C）', None
    else:
        reason, returncode = f'{type(failure).__name__}：{failure}', None
    try:
        return run_state.log_event(run, dict(time=run_state.utc_stamp(), event='interrupted', reason=reason, returncode=returncode, ledger=ledger))
    except OSError:
        return None


def execute(run, table, command, env=None, start=None, guard=None):
    """按运行目录状态执行（run_state 的状态表）；返回状态记录。start/guard 可注入（单测）。"""
    from rl.autodl import prune, run_state
    from rl.autodl.reward.reward_fn import Ledger
    env = os.environ if env is None else env
    start = start or (lambda cmd, env=None: subprocess.Popen(cmd, env=env))
    if guard is None:
        from rl.autodl.gpu_guard import ensure_exclusive
        guard = ensure_exclusive
    run = Path(run)
    total = int(table['trainer.total_training_steps'])
    checkpoints = Path(table['trainer.default_local_dir'])
    state = run_state.training_state(run, total)
    print('[r2-launch] 状态 ' + json.dumps({k: state[k] for k in ('state', 'reason', 'action')}, ensure_ascii=False), flush=True)
    if state['state'] == 'inconsistent':
        raise RuntimeError('运行目录状态不一致，拒绝启动：' + state['reason'])
    if state['state'] in ('done', 'export'):
        if _taskset_v6(env):                             # v6.2：启动记录必须以 final_seal 收尾（封印账本与记这一行之间崩溃时补记）
            run_state.ensure_final_seal_event(run, state['ledger'])
        return state
    if state['state'] in ('fresh', 'restart', 'resume'):
        if state['state'] == 'restart':
            run_state.archive_stale(run, state['reason'])
        if state['state'] == 'resume':
            prune.snapshot_adapters(checkpoints, run)      # 保存后、快照前崩溃时补上中间 adapter
        disk = env.get('R2_DATA_DISK', defaults()['hardware']['data_disk'])
        problem = watch_disks(disk)
        if problem:
            raise RuntimeError(problem + '，拒绝启动')
        exclusive = guard(str(run))
        (run/'metrics').mkdir(parents=True, exist_ok=True)
        child = verl_env(env, run, _bool(env.get('R2_SMOKE', '0')), seed=table.get('data.seed'))
        # v6.2 第二轮（只在 R2_TASKSET=v6；v5 的 launches.jsonl 与 v6.1 相同）：launch 行另记总步数与启动时账本的概况
        # （ledger.last_train_step = 账本最后一个会话边界之后最后封印的训练步；续跑或从头重训时，它就是被中断的那一段会话完成到第几步）。
        # verl 非正常结束时另记一行 interrupted（见 record_interruption）。
        disclose = _taskset_v6(env)
        run_state.log_event(run, dict(time=run_state.utc_stamp(), event='launch', state=state['state'], resume_from=state['resumable'],
                                      keep=table.get('trainer.max_actor_ckpt_to_keep'), ray_address=child['RAY_ADDRESS'],
                                      ray_tmpdir=child['RAY_TMPDIR'], guard=exclusive,
                                      **(dict(total_steps=total, ledger=state['ledger']) if disclose else {})))
        process = start(command, env=child)
        failure = None
        try:
            while process.poll() is None:
                problem = watch_disks(disk)
                if problem:
                    process.terminate()
                    raise RuntimeError(problem + '；已停止，请清理/扩容后原样重跑（从最新检查点续跑）')
                time.sleep(5)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        except (Exception, KeyboardInterrupt) as exc:
            failure = exc
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
            if failure is not None and disclose:
                record_interruption(run, failure)
        step = prune.resumable_step(checkpoints)
        if step is None or step < total:
            raise RuntimeError(f'verl 正常退出但最新检查点={step} < TOTAL_STEPS={total}；不写 final_seal')
    # finalize（含 verl 刚正常结束）：快照最终 adapter → 账本 final_seal；随后 run_condition.sh 执行 export_adapter。
    prune.snapshot_adapters(checkpoints, run)
    Ledger(env['R2_REWARD_LOG']).finalize()
    run_state.log_event(run, dict(time=run_state.utc_stamp(), event='final_seal', step=prune.resumable_step(checkpoints)))
    return state


def main():
    from rl.harness.eval import source_manifest
    from rl.harness.runtime import configure
    from rl.autodl.hardware import plan
    from rl.autodl import config_check
    configure()  # 适配事项 4：R2_RUNTIME_DIR 不在 trusted 根内时直接拒绝（否则 L3 100% infra_failure）
    source_manifest()
    hw = plan()
    table = values(hw=hw)
    args = [render(k, v) for k, v in table.items()]
    if _taskset_v6(os.environ):
        from rl.v6.settings import check_bypass_env
        check_bypass_env('launch')                       # V76：手动 launch / run_condition.sh 也检查放行开关
        from rl.v6.settings import check_data_manifest as check_v6
        check_v6(os.environ['R2_DATA_DIR'], table['data.max_prompt_length'], condition(os.environ))
        check_keep_v62(table['trainer.max_actor_ckpt_to_keep'], _bool(_env(os.environ, 'R2_SMOKE', '0')))
    else:
        check_data_manifest(os.environ['R2_DATA_DIR'], table['data.max_prompt_length'])
    command = [sys.executable, '-m', 'verl.trainer.main_ppo', *args, *hydra_overrides()]
    # Hydra 严格配置验证 + 插值解析；stdout 只在内存中检查，避免环境里的地址/密钥外泄。
    resolved = resolved_config(command)
    # v6.2 M8：v6 另外断言训练 rollout 与验证的采样参数（temperature 1.0 / top_p 1 / top_k −1 / n 8；验证贪心）；v5 不变。
    config_check.check_resolved(resolved, table, sampling=_taskset_v6(os.environ))
    config_check.instantiate(resolved)
    preflight()
    print(json.dumps(dict(hardware=hw, check='resolved config + CPU instantiation + reward preflight PASS'), ensure_ascii=False))
    if '--check' in sys.argv:
        return
    run = Path(os.environ['R2_RUN_DIR'])
    keep = table['trainer.max_actor_ckpt_to_keep']
    if keep == 2:   # F1：两份检查点并存是否允许，由 disk.py 预算决定（不足即拒绝，不静默降级）
        from rl.autodl import disk
        disk.check('train', run, os.environ.get('R2_EXPERIMENT_DIR'), keep=keep)
    config = run_config(table, args, resolved=resolved)
    path = run/'run_config.json'
    if path.exists() and not same_run_config(json.loads(path.read_text()), config):
        raise ValueError('续跑配置变化（含奖励代码哈希），使用新运行目录')
    if not path.exists():
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    execute(run, table, command)


if __name__ == '__main__':
    main()
