"""一键运行全部九种算法（含 TRPO），汇总真实训练和独立评估结果。"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from .config import ALGORITHMS, Config
from .data import write_csv, write_json
from .train import run_experiment


def summarize(output, summaries):
    rows = []
    for summary in summaries:
        rows.append({"algorithm": summary["config"]["algorithm"], "seed": summary["config"]["seed"],
                     "environment": summary["environment"], "steps": summary["training_steps"],
                     "mean_return": summary["evaluation"]["mean_return"],
                     "std_return": summary["evaluation"]["std_return"],
                     "random_return": summary["random_baseline"]["mean_return"],
                     "value_rmse": summary.get("value_rmse", ""),
                     "training_seconds": summary["training_seconds"]})
    write_json(output / "summary.json", summaries)
    write_csv(output / "summary.csv", rows)
    lines = ["# 强化学习训练与测试结果", "", "由 benchmark.py 从实际运行文件生成。使用最终模型和独立评估种子，未按测试分数选择模型。", "",
             "| 算法 | 种子 | 环境 | 训练步数 | 测试回报 mean ± std | 随机策略回报 | TD 价值 RMSE | 训练秒数 |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        rmse = f"{row['value_rmse']:.6f}" if row["value_rmse"] != "" else "—"
        lines.append(f"| {row['algorithm']} | {row['seed']} | {row['environment']} | {row['steps']} | "
                     f"{row['mean_return']:.3f} ± {row['std_return']:.3f} | {row['random_return']:.3f} | "
                     f"{rmse} | {row['training_seconds']:.1f} |")
    lines += ["", "说明：", "", "- FrozenLake 回报 0/1，平均回报即成功率；默认关闭打滑。",
              "- TD(0) 评估固定随机策略的价值，不进行策略优化，应用价值 RMSE 判断学习效果。",
              "- DP 输入为完整 MDP，所以环境训练步数为 0；迭代残差见对应 train_updates.csv。",
              "- CartPole 每回合最多 500 分。这里的 std 是评估回合间标准差，不是多训练种子的置信区间。",
              "- 单个种子的结果只是教学复现实验；不同机器和依赖版本可能得到不同结果。",
              "- 各运行子目录包含模型、轨迹、配置、评估结果和 training.png。", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "quick", "standard"), default="standard")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="只跳过配置一致且已有 summary.json 的完整运行")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(__file__).parent / "runs" / f"suite_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=args.resume)
    episodes, steps, evaluation = {"smoke": (20, 256, 2), "quick": (3000, 5000, 10),
                                   "standard": (15000, 60000, 30)}[args.profile]
    summaries = []
    for seed in args.seeds:
        for algorithm in args.algorithms:
            config = Config(algorithm=algorithm, seed=seed, episodes=episodes, steps=steps,
                            eval_episodes=evaluation)
            if args.profile == "smoke":
                config.warmup, config.batch_size = 32, 16
                config.rollout_steps, config.update_epochs = 64, 2
            directory = output / (algorithm if len(args.seeds) == 1 else f"{algorithm}_seed{seed}")
            if args.resume and (directory / "summary.json").exists():
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                if summary["config"] != asdict(config):
                    raise ValueError(f"existing configuration differs: {directory}")
                print(f"Reusing completed run: {directory}", flush=True)
            else:
                summary = run_experiment(config, directory, plot=not args.no_plot)
            summaries.append(summary)
            summarize(output, summaries)
    print(f"Results: {output / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
