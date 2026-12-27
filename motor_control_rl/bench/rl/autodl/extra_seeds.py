"""D13：对 C-hi / C-lo 追加训练种子的作业规划（训练 + post 评测 + collect 由 `run_all.sh seeds` /
`python -m rl.autodl.pipeline seeds` 执行，R2_EXTRA_SEEDS=43,44；本模块单独运行时只训练）。

用法（在 trusted 根目录，环境同 run_condition.sh）：
  python -m rl.autodl.extra_seeds --seeds 43,44 [--conditions C-hi,C-lo] [--steps 150] [--dry-run]
每个 (条件, 种子) 使用独立运行目录 $R2_EXPERIMENT_DIR/<条件>-<种子>，SEED 经 launch 进入 verl data.seed
（训练数据顺序；verl 0.6.1 的 vLLM 采样种子不可配置，见 CHANGELOG_PHASE1_verl.md D13）。
已存在的运行目录按 run_condition 的续跑规则处理（配置变化即拒绝）。
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')        # v6.3 training.seeds_v6_3：C-mf 两臂也追加种子（43、44）


def parse_seeds(text):
    seeds = []
    for part in text.split(','):
        part = part.strip()
        if not part.isdigit():
            raise ValueError('种子必须是非负整数：' + part)
        seeds.append(int(part))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('种子列表为空或有重复')
    return seeds


def jobs(conditions, seeds, experiment_dir, steps):
    for condition in conditions:
        if condition not in ALLOWED:
            raise ValueError(f'追加种子只覆盖 {ALLOWED}（D13）：{condition}')
        for seed in seeds:
            yield dict(R2_CONDITION=condition, SEED=str(seed), TOTAL_STEPS=str(steps),
                       R2_RUN_DIR=str(Path(experiment_dir)/f'{condition}-{seed}'))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', required=True)
    p.add_argument('--conditions', default='C-hi,C-lo')     # 单独运行时的缺省与 v6.2 相同；v6.3 的登记运行由 rl.v6.stages.registered_extra_jobs 给出
    p.add_argument('--steps', type=int, default=int(os.getenv('MAIN_STEPS', '150')))
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    planned = list(jobs([c.strip() for c in a.conditions.split(',')], parse_seeds(a.seeds), os.environ['R2_EXPERIMENT_DIR'], a.steps))
    for job in planned:
        print(' '.join(f'{k}={v}' for k, v in job.items()), flush=True)
        if not a.dry_run:
            subprocess.run(['bash', str(ROOT/'rl/autodl/configs/run_condition.sh')], env={**os.environ, **job}, check=True, cwd=ROOT)
    return planned


if __name__ == '__main__':
    main()
    sys.exit(0)
