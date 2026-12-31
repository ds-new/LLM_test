#!/usr/bin/env python3
"""把已经跑完的训练回填到 wandb（每个训练 run 一个 wandb run，固定 id，可重复运行）。

  python tools/wandb_kit/backfill.py --dry-run              # 只打印将创建的 run、指标、步数、前后各 2 行
  python tools/wandb_kit/backfill.py                        # 上传（先 `wandb login`）
  python tools/wandb_kit/backfill.py --offline              # 写离线目录，之后 `wandb sync <目录>/wandb/offline-run-*`
  python tools/wandb_kit/backfill.py --only r1zero          # 只传一个项目：r1zero | t2s_v1 | t2s_v2
  python tools/wandb_kit/backfill.py --check                # 登录与连通预检（不打印密钥）

训练机开机后补 Text-to-SQL v2 的全量逐步表 / TensorBoard 到同一个 run：
  python tools/wandb_kit/backfill.py --only t2s_v2 --t2s-v2-full train_curves_full.csv \\
      --t2s-v2-tb cost_s1=ckpt/cost_s1/tb --t2s-v2-tb nocost_s1=...
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sources  # noqa: E402
from wkcommon import DEFAULT_HOME, Uploader, check, describe, load_wandb, log, wandb_app_url  # noqa: E402

PROJECT_OF = {"r1zero": sources.R1Z_PROJECT, "t2s_v1": sources.T2S_PROJECT, "t2s_v2": sources.T2S_PROJECT}


def build_parser():
    ap = argparse.ArgumentParser(description="回填已完成训练的曲线到 wandb")
    ap.add_argument("--repo", default=str(HERE.parent.parent), help="LLM_test 仓库根目录（默认：本文件上两级）")
    ap.add_argument("--only", choices=["r1zero", "t2s_v1", "t2s_v2"], default=None)
    ap.add_argument("--dry-run", action="store_true", help="不连 wandb，只打印计划")
    ap.add_argument("--verbose", action="store_true", help="dry-run 时打印完整的行与 config")
    ap.add_argument("--offline", action="store_true", help="写 wandb 离线目录（不需要网络）")
    ap.add_argument("--offline-dir", default=str(DEFAULT_HOME / "offline"), help="离线目录（默认 ~/.wandb_kit/offline）")
    ap.add_argument("--wandb-dir", default=str(DEFAULT_HOME / "runs"), help="在线模式下 wandb 本地缓存目录")
    ap.add_argument("--state", default=str(DEFAULT_HOME / "backfill_state.json"), help="本地进度记录")
    ap.add_argument("--entity", default=None, help="wandb entity（默认：登录用户的默认 entity）")
    ap.add_argument("--project-prefix", default="", help="项目名前缀，例如 test- → test-r1zero-qwen3-8b")
    ap.add_argument("--id-suffix", default="", help="run id 后缀（想另起一套 run 时用，例如 -try2）")
    ap.add_argument("--run", action="append", default=[], help="只处理指定的 run id（可重复）")
    ap.add_argument("--t2s-v2-full", default=None, help="训练机导出的 train_curves_full.csv（含 run、step 两列）")
    ap.add_argument("--t2s-v2-tb", action="append", default=[], help="RUN=TensorBoard 目录，RUN 如 cost_s1 / c1（可重复）")
    ap.add_argument("--check", action="store_true", help="只做登录与连通预检")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.check:
        ok = check()
        if ok == 0:
            try:
                import wandb  # noqa: F401

                return check(wandb)
            except ImportError:
                print("没有 wandb 包：pip install wandb")
                return 1
        return ok
    repo = Path(args.repo)
    if args.only in (None, "r1zero", "t2s_v1") and not (repo / sources.R1Z_DIR).exists() and not (repo / sources.T2S_V1_DIR).exists():
        sys.exit(f"{repo} 不像 LLM_test 仓库根目录（找不到 results/…），请用 --repo 指定")
    specs = sources.all_specs(repo, only=args.only, v2_full=args.t2s_v2_full, v2_tb=args.t2s_v2_tb)
    if args.run:
        specs = [s for s in specs if s.run_id in args.run]
    if args.dry_run:
        by_proj = {}
        for s in specs:
            by_proj.setdefault(s.project, []).append(s)
        mode = "离线" if args.offline else "在线"
        print(f"dry-run（{mode}模式；不连 wandb、不需要 wandb 包）。仓库：{repo.resolve()}")
        total_steps = 0
        for proj, ss in by_proj.items():
            print(f"\n== 项目 {args.project_prefix}{proj}（entity：{args.entity or '登录用户默认'}）：{len(ss)} 个 run")
            for s in ss:
                print(describe(s, args.project_prefix, args.verbose, args.id_suffix))
                total_steps += len(s.all_rows())
        print(f"\n合计 {len(specs)} 个 run、{total_steps} 个有数据的步。去掉 --dry-run 即上传；重复运行不会产生重复 run 或重复步。")
        return 0
    wandb = load_wandb()
    if not args.offline:
        rc = check(wandb, verbose=True)
        if rc != 0:
            print("在线预检没通过。可以先 `wandb login`，或加 --offline 写离线目录，之后 `wandb sync`。")
            return rc
    up = Uploader(wandb, entity=args.entity, project_prefix=args.project_prefix,
                  mode="offline" if args.offline else "online",
                  wandb_dir=args.offline_dir if args.offline else args.wandb_dir, state_path=args.state,
                  id_suffix=args.id_suffix)
    results = []
    for s in specs:
        log(f"{up.project(s)} / {s.run_id}{args.id_suffix} …")
        r = up.upload(s)
        results.append(r)
        log(f"  {r['status']}：新记 {r.get('logged', 0)} 步，跳过已有 {r.get('skipped_steps', 0)} 步，"
            f"补充 {r.get('supp_logged', 0)} 行，最后一步 {r.get('last_step')}" + (f"  {r['url']}" if r.get("url") else ""))
    if args.offline:
        print(f"\n离线 run 写在 {args.offline_dir}/wandb/offline-run-*。在能连 wandb 的电脑上运行：")
        print(f"  wandb sync {args.offline_dir}/wandb/offline-run-*")
    else:
        projs = sorted({up.project(s) for s in specs})
        print(f"\n完成。到 {wandb_app_url()}/<你的用户名>/<项目> 查看：" + "、".join(projs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
