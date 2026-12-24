"""One GRPO run with verl 0.6.1 + vLLM 0.11.0. Same settings as the registered motor runs, except: binary reward, 1,024-token prompts, no validation passes
(so no result is logged), and checkpoints that hold only the LoRA adapter (a run that is interrupted starts again from step 0 with the same seed).
usage: python -m apx.train --arm hi --seed 42 --lr 3e-5 --model PATH --data DIR --run DIR --steps 300 [--max-response 1024] [--check]"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .settings import ARMS, EVAL_STEPS, TRAIN, VERSION, clean_env

HERE = Path(__file__).resolve().parent


def values(a):
    n = TRAIN['answers']; run = str(Path(a.run).resolve())
    return {
        'algorithm.adv_estimator': 'grpo', 'algorithm.use_kl_in_reward': False,
        'data.train_files': f'{a.data}/train.parquet', 'data.val_files': f'{a.data}/dev.parquet', 'data.train_batch_size': TRAIN['prompts_per_step'],
        'data.max_prompt_length': 1024, 'data.max_response_length': a.max_response, 'data.filter_overlong_prompts': False, 'data.truncation': 'error',
        'data.shuffle': True, 'data.seed': a.seed,
        'actor_rollout_ref.model.path': a.model, 'actor_rollout_ref.model.lora_rank': TRAIN['lora_rank'], 'actor_rollout_ref.model.lora_alpha': TRAIN['lora_alpha'],
        'actor_rollout_ref.model.target_modules': 'all-linear', 'actor_rollout_ref.model.trust_remote_code': False, 'actor_rollout_ref.model.use_remove_padding': True,
        'actor_rollout_ref.actor.optim.lr': a.lr, 'actor_rollout_ref.actor.ppo_mini_batch_size': TRAIN['prompts_per_step'], 'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 1,
        'actor_rollout_ref.actor.use_dynamic_bsz': True, 'actor_rollout_ref.actor.ppo_max_token_len_per_gpu': 16384, 'actor_rollout_ref.actor.use_kl_loss': False,
        'actor_rollout_ref.actor.clip_ratio_low': TRAIN['clip_low'], 'actor_rollout_ref.actor.clip_ratio_high': TRAIN['clip_high'],
        'actor_rollout_ref.actor.fsdp_config.param_offload': False, 'actor_rollout_ref.actor.fsdp_config.optimizer_offload': False,
        'actor_rollout_ref.actor.checkpoint.save_contents': ['extra'],
        'actor_rollout_ref.rollout.name': 'vllm', 'actor_rollout_ref.rollout.mode': 'sync', 'actor_rollout_ref.rollout.load_format': 'safetensors', 'actor_rollout_ref.rollout.layered_summon': True,
        'actor_rollout_ref.rollout.n': n, 'actor_rollout_ref.rollout.tensor_model_parallel_size': 1, 'actor_rollout_ref.rollout.gpu_memory_utilization': 0.55,
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu': 1, 'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu': 24576, 'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu': 24576,
        'actor_rollout_ref.rollout.calculate_log_probs': True,
        'reward_model.reward_manager': 'batch', 'reward_model.launch_reward_fn_async': False,
        'custom_reward_function.path': str(HERE / 'verl_reward.py'), 'custom_reward_function.name': 'compute_score_batch',
        'trainer.balance_batch': False, 'trainer.n_gpus_per_node': a.gpus, 'trainer.nnodes': 1, 'trainer.total_training_steps': a.steps,
        'trainer.val_before_train': False, 'trainer.test_freq': -1, 'trainer.save_freq': TRAIN['save_every'] if a.steps >= TRAIN['save_every'] else a.steps,
        'trainer.logger': ['console', 'file'], 'trainer.rollout_data_dir': f'{run}/rollouts', 'trainer.resume_mode': 'disable', 'trainer.default_local_dir': f'{run}/checkpoints',
        'trainer.project_name': 'A2', 'trainer.experiment_name': f'{a.arm}-{a.seed}'}


EXPECT = {'actor_rollout_ref.rollout.temperature': 1.0, 'actor_rollout_ref.rollout.top_p': 1, 'actor_rollout_ref.rollout.top_k': -1, 'actor_rollout_ref.rollout.n': TRAIN['answers'],
          'actor_rollout_ref.actor.use_kl_loss': False, 'actor_rollout_ref.model.lora_rank': TRAIN['lora_rank'],
          'actor_rollout_ref.actor.checkpoint.save_contents': ['extra'], 'algorithm.adv_estimator': 'grpo', 'trainer.val_before_train': False}


def render(v): return [f'{k}={x if isinstance(x, str) else json.dumps(x)}' for k, x in v.items()]


def lookup(d, key):
    for k in key.split('.'): d = d[k]
    return d


def check_resolved(cfg, **more):
    want = {**EXPECT, **more}; bad = {k: lookup(cfg, k) for k, v in want.items() if lookup(cfg, k) != v}
    if bad: raise SystemExit(f'refused: resolved verl config differs from the registered settings: {bad}')


def environment(a, run):
    e = clean_env(); e.update(PYTHONPATH=f"{HERE / 'seed_patch'}:{HERE.parent}", PYTHONDONTWRITEBYTECODE='1', APX_ARM=a.arm, R2_SEED_PATCH='1', R2_SAMPLING_SEED=str(a.seed), R2_LORA_INIT_SEED=str(1000 + a.seed),
             R2_RUN_DIR=str(run), RAY_ADDRESS='local', RAY_TMPDIR='/tmp/apx-ray', VERL_FILE_LOGGER_PATH=str(run / 'metrics.jsonl'), VLLM_USE_FLASHINFER_SAMPLER='0', HYDRA_FULL_ERROR='1')
    return e


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def stalled(run, t0, first=2700, later=1800):
    """no line in metrics.jsonl for 30 minutes (45 before the first one): the run hangs"""
    f = run / 'metrics.jsonl'; seen = f.exists() and f.stat().st_size > 0
    return f"no training step for {(later if seen else first) // 60} minutes" if time.time() - (f.stat().st_mtime if seen else t0) > (later if seen else first) else None


def low_disk(run):
    for d, gb in ((run, 8), ('/', 3)):
        if shutil.disk_usage(d).free < gb * 1e9: return f'less than {gb} GB free on {d}'


def main():
    ap = argparse.ArgumentParser()
    for k in ('arm', 'model', 'data', 'run'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--steps', type=int, required=True); ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--max-response', type=int, default=1024); ap.add_argument('--gpus', type=int, default=2); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    if a.arm not in ARMS: raise SystemExit('unknown arm')
    run = Path(a.run).resolve()
    if (run / 'DONE').exists(): print('already done', run); return
    if run.exists() and any(run.iterdir()):
        k = 1
        while (old := run.with_name(f'{run.name}.interrupted-{k}')).exists(): k += 1
        run.rename(old); print('earlier attempt moved to', old)
    run.mkdir(parents=True, exist_ok=True); args = render(values(a)); cmd = [sys.executable, '-m', 'verl.trainer.main_ppo', *args, f'hydra.run.dir={run}/hydra']; env = environment(a, run)
    import yaml
    check_resolved(yaml.safe_load(subprocess.run(cmd + ['--cfg', 'job', '--resolve'], check=True, text=True, stdout=subprocess.PIPE, env=env).stdout), **{'actor_rollout_ref.actor.optim.lr': a.lr, 'trainer.total_training_steps': a.steps, 'data.seed': a.seed})
    cfg = dict(version=VERSION, arm=a.arm, seed=a.seed, lr=a.lr, steps=a.steps, model=a.model, overrides=args, sources={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, data=json.loads((Path(a.data) / 'manifest.json').read_text()))
    (run / 'run_config.json').write_text(json.dumps(cfg, indent=1)); print('config check passed', flush=True)
    if a.check: return
    if (why := low_disk(run)): raise SystemExit('refused: ' + why)
    t0 = time.time(); log = open(run / 'train.log', 'w'); p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        while p.poll() is None:
            if (why := low_disk(run) or stalled(run, t0)): p.terminate(); raise SystemExit('stopped: ' + why)
            time.sleep(5)
    finally:
        if p.poll() is None:
            p.terminate()
            try: p.wait(60)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        log.close()
    if p.returncode: raise SystemExit(f'verl exited with {p.returncode}; see {run}/train.log')
    out = {}
    for d in sorted((run / 'checkpoints').glob('global_step_*'), key=lambda d: int(d.name[12:])):
        src = d / 'actor' / 'lora_adapter'; dst = run / 'adapters' / f'step_{d.name[12:]}'; dst.parent.mkdir(exist_ok=True)
        if (src / 'adapter_model.safetensors').stat().st_size < 1e6: raise SystemExit(f'adapter in {src} holds no weights')
        shutil.move(src, dst); out[d.name[12:]] = sha(dst / 'adapter_model.safetensors')
    if str(a.steps) not in out: raise SystemExit('no adapter for the last step')
    for k in set(out) - {str(a.steps), *map(str, EVAL_STEPS)}: shutil.rmtree(run / 'adapters' / f'step_{k}')           # never evaluated; its digest stays in DONE
    ev = [json.loads(x) for x in (run / 'seed_patch.jsonl').read_text().splitlines()] if (run / 'seed_patch.jsonl').exists() else []
    if {(e['kind'], e['seed']) for e in ev if e['kind'] != 'glm_lora'} != {('vllm', a.seed), ('lora', 1000 + a.seed)}: raise SystemExit(f'seed patch did not take effect: {ev}')
    if json.loads((Path(a.model) / 'config.json').read_text()).get('model_type') == 'glm4' and not any(e['kind'] == 'glm_lora' for e in ev): raise SystemExit(f'the correction of the LoRA modules of GLM-4 did not take effect: {ev}')
    shutil.rmtree(run / 'checkpoints'); (run / 'DONE').write_text(json.dumps(dict(adapters=out, seconds=round(time.time() - t0), finished=time.strftime('%F %T')), indent=1)); print('done', out)


if __name__ == '__main__': main()
