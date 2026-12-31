"""verl 0.6.1 批量 reward manager 扩展（r2_batch）+ 训练步数补丁。

由 verl 以 custom_reward_function.path 按文件路径加载（verl/trainer/ppo/reward.py:get_custom_reward_fn，
模块名 custom_module），加载发生在 TaskRunner 进程内、RayPPOTrainer 构造之前（verl/trainer/main_ppo.py run()），
训练循环与同步判分也在该进程内执行，所以这里对 RayPPOTrainer 打的补丁对训练和验证都生效。

global_steps 补丁（D3）：verl 0.6.1 只把步数写进生成批（ray_trainer.py:1030 gen_batch.meta_info）；
奖励批由 `batch`（pop 后剩余部分，其 meta_info 不含步数，protocol.py:728-759）repeat+union 得到，
rollout 输出也不带步数（vllm_rollout_spmd.py:448），因此奖励侧拿不到。补丁在 _get_gen_batch 入口把
trainer 的真实 self.global_steps 写入输入批的 meta_info：训练（ray_trainer.py:1027）与验证（:570）都经过
_get_gen_batch；pop 不带走 meta（:755-759），repeat 共享 meta（:1016-1020），union 只在同键时断言相等
（utils/py_functional.py:157-160），所以步数原样到达 reward manager。值就是 trainer 的步数（续跑时为
检查点步数+1），不是推算或伪造。

检查点轮换补丁（D6 / F1）：verl 的 max_actor_ckpt_to_keep 只在同一进程内轮换（fsdp_checkpoint_manager.py:204-213 的
previous_saved_paths 续跑后为空），续跑后的下一次保存会让新旧两份约 18 GB 的检查点并存。补丁包住 _save_checkpoint
（TaskRunner 进程，ray_trainer.py:777-835）：保存前 prune.rotate_before_save、保存后 prune.rotate_after_save，
按 R2_KEEP_CKPTS（TaskRunner 继承 launch 的环境）：1 = 先删旧再写新（与 verl 自身"先删后写"相同，有崩溃窗口）；
2 = 先写新、核验（tracker 已指向新目录、分片与 data.pt 在）再删旧。adapter 快照只取 tracker 指向的完整检查点。

EOS 与 finish_reason（裁决 R8）：唯一实现是 reward_fn.generation_eos_ids / finish_reason，这里只调用。
置毒（R8）：唯一状态在 reward_fn（check_poison/poison）；manager 内任何异常也写入同一状态，两层行为一致。
"""
from collections import Counter
import os
from numbers import Integral
from verl.workers.reward_manager import register
from verl.workers.reward_manager.batch import BatchRewardManager
from rl.autodl.reward import reward_fn as _reward_fn
from rl.autodl.reward.reward_fn import compute_score_batch  # noqa: F401  verl 按 custom_reward_function.name 取用

SUPPORTED_VERL = ('0.6.1',)
_PATCH_MARK = '_r2_global_steps_patch'
_ROTATION_MARK = '_r2_checkpoint_rotation_patch'
_FLUSH_MARK = '_r2_file_logger_flush_patch'


def install_global_steps_patch(trainer_cls):
    """给 trainer 类的 _get_gen_batch 套一层：先写 batch.meta_info['global_steps']=self.global_steps 再调原函数。

    幂等；返回 True 表示本次安装、False 表示已安装。缺少 _get_gen_batch 时抛错（接口变化必须人工核对）。
    """
    current = getattr(trainer_cls, '_get_gen_batch', None)
    if current is None:
        raise RuntimeError('RayPPOTrainer 没有 _get_gen_batch；verl 接口已变，global_steps 补丁不可用')
    if getattr(current, _PATCH_MARK, False):
        return False
    original = current

    def _get_gen_batch(self, batch):
        step = self.global_steps
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError(f'trainer.global_steps 非法：{step!r}')
        previous = batch.meta_info.get('global_steps')
        if previous is not None and previous != step:
            raise ValueError('批 meta_info 已有不同的 global_steps；拒绝覆盖')
        batch.meta_info['global_steps'] = int(step)
        return original(self, batch)

    setattr(_get_gen_batch, _PATCH_MARK, True)
    _get_gen_batch.__wrapped__ = original
    trainer_cls._get_gen_batch = _get_gen_batch
    return True


def install_checkpoint_rotation_patch(trainer_cls):
    """给 _save_checkpoint 套一层：保存前 rotate_before_save，保存后核验并 rotate_after_save（R2_KEEP_CKPTS）。幂等。"""
    current = getattr(trainer_cls, '_save_checkpoint', None)
    if current is None:
        raise RuntimeError('RayPPOTrainer 没有 _save_checkpoint；verl 接口已变，检查点轮换补丁不可用')
    if getattr(current, _ROTATION_MARK, False):
        return False
    original = current

    def _save_checkpoint(self):
        from rl.autodl import prune
        directory = self.config.trainer.default_local_dir
        keep = prune.checkpoint_keep()
        prune.rotate_before_save(directory, int(self.global_steps), keep)
        result = original(self)
        prune.rotate_after_save(directory, int(self.global_steps), keep)
        return result

    setattr(_save_checkpoint, _ROTATION_MARK, True)
    _save_checkpoint.__wrapped__ = original
    trainer_cls._save_checkpoint = _save_checkpoint
    return True


def install_file_logger_flush_patch(logger_cls):
    """指标落盘补丁（v6.1，V94）：verl 0.6.1 的 FileLogger.log 只写进缓冲（verl/utils/tracking.py:241-243，finish 才 close）。
    训练进程被 kill 时（冒烟第一段按设计在第 3 步封印后 kill；另有 OOM、关机）缓冲里的步全部丢失：2026-12-10 AutoDL 实测冒烟第一段的
    metrics-*.jsonl 为 0 字节，smoke.probs_diff 要求的第 1、2 步指标因此缺失，正式运行的 sync_audit 在中断点前也会缺步。
    补丁在每次 log 之后 flush + fsync。幂等。"""
    current = getattr(logger_cls, 'log', None)
    if current is None:
        raise RuntimeError('FileLogger 没有 log；verl 接口已变，指标落盘补丁不可用')
    if getattr(current, _FLUSH_MARK, False):
        return False
    original = current

    def log(self, data, step):
        result = original(self, data, step)
        self.fp.flush()
        os.fsync(self.fp.fileno())
        return result
    setattr(log, _FLUSH_MARK, True)
    log.__wrapped__ = original
    logger_cls.log = log
    return True


def _verl_installed():
    """reward_manager 是真实 verl 模块（有 __file__）时为 True；CPU 单测注入的桩模块为 False。"""
    import sys
    module = sys.modules.get('verl.workers.reward_manager')
    return module is not None and getattr(module, '__file__', None) is not None


def install_for_installed_verl():
    """加载的是真实 verl 时必须成功打补丁（版本不符直接抛错）；桩模块（CPU 单测）时返回 None。"""
    if not _verl_installed():
        return None
    import verl
    if verl.__version__ not in SUPPORTED_VERL:
        raise RuntimeError(f'global_steps 补丁只对 verl {SUPPORTED_VERL} 核对过，当前 {verl.__version__}')
    from verl.trainer.ppo import ray_trainer
    install_global_steps_patch(ray_trainer.RayPPOTrainer)
    install_checkpoint_rotation_patch(ray_trainer.RayPPOTrainer)
    from verl.utils import tracking           # Tracking 在 RayPPOTrainer.fit（本进程）里构造 FileLogger
    install_file_logger_flush_patch(tracking.FileLogger)
    return verl.__version__


PATCHED_VERL_VERSION = install_for_installed_verl()


@register('r2_batch')
class R2BatchRewardManager(BatchRewardManager):
    def __call__(self, data, return_dict=False):
        # verl compute_reward 捕获异常后会再调一次（reward.py:179-186）；判分有副作用（L3、账本），
        # 所以首次异常即置毒并原样抛出，第二次调用直接 RuntimeError，训练停止而不是重复判分。
        # 置毒状态与 reward_fn.compute_score_batch 共用（R8）：任一层失败，两层随后都拒绝。
        _reward_fn.check_poison()
        try:
            return super().__call__(data, return_dict=return_dict)
        except BaseException as error:
            _reward_fn.poison(error)
            raise

    def _eos(self):
        if getattr(self, 'r2_eos_ids', None) is None:
            # R8：唯一实现 = generation_config.json 全部 eos_token_id ∪ tokenizer.eos_token_id；缺失即报错，不静默回退。
            path = os.environ.get('MODEL_PATH') or getattr(self.tokenizer, 'name_or_path', None)
            if not path:
                raise ValueError('无法定位模型目录读取 generation_config.json（设置 MODEL_PATH）')
            eos = getattr(self.tokenizer, 'eos_token_id', None)
            self.r2_eos_ids = _reward_fn.generation_eos_ids(path, int(eos) if isinstance(eos, Integral) else None)
        return self.r2_eos_ids

    def verify(self, data):
        # v6（R2_TASKSET=v6）的验证集是训练分区留出的 train-val（V36）；v5 仍为 dev 子集。
        val_splits = ('trainval',) if os.getenv('R2_TASKSET', 'v5') == 'v6' else ('dev',)
        validation = all(e.get('split') in val_splits for e in data.non_tensor_batch['extra_info'])
        if bool(data.meta_info.get('validate', False)) != validation:
            raise ValueError('verl 验证标志与数据 split 不一致')
        if 'global_steps' not in data.meta_info:
            raise ValueError('verl 未传 global_steps；需核对 trainer 补丁，禁止伪造步数')
        step = data.meta_info['global_steps']
        if isinstance(step, bool) or not isinstance(step, Integral) or step < (0 if validation else 1):
            raise ValueError(f'global_steps 非法：{step!r}')
        uids = data.non_tensor_batch.get('uid')
        if uids is None:
            raise ValueError('verl 未传 GRPO uid')
        prompt_len = data.batch['prompts'].shape[-1]
        counts = Counter()
        indices = data.non_tensor_batch.get('r2_sample_index')
        if len(data.non_tensor_batch['extra_info']) != len(uids):
            raise ValueError('uid/extra_info 长度不一致')
        if indices is not None and len(indices) != len(uids):
            raise ValueError('回答序号长度不一致')
        if indices is not None and any(isinstance(i,bool) or not isinstance(i,Integral) for i in indices):
            raise ValueError('回答序号必须为整数')
        eos = self._eos()
        for i, original in enumerate(data.non_tensor_batch['extra_info']):
            e = dict(original)
            group = str(uids[i])
            length = int(data.batch['attention_mask'][i,prompt_len:].sum())
            tokens = data.batch['responses'][i,:length]
            # EOS 缺失（写满 max_response_length 或空回答）→ length，判零（reward_fn.finish_reason 唯一实现）。
            e.update(group_id=group, sample_index=int(indices[i]) if indices is not None else counts[group], step=int(step),
                     validation=validation, finish_reason=_reward_fn.finish_reason(tokens, eos))
            counts[group] += 1
            data.non_tensor_batch['extra_info'][i] = e
        from rl.autodl.reward.sample_identity import validate_group_order
        validate_group_order([dict(e,uid=str(uids[i])) for i,e in enumerate(data.non_tensor_batch['extra_info'])],
                             1 if validation else int(os.getenv('R2_N','8')))
        return super().verify(data)
