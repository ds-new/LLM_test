"""Bug Hunt 命令行。

    python -m rl_algorithms_lab.bug_hunt                       # 列出所有 case
    python -m rl_algorithms_lab.bug_hunt check 1               # 检查 case 1 是否修好（只告诉你对不对）
    python -m rl_algorithms_lab.bug_hunt check all             # 检查全部 case
    python -m rl_algorithms_lab.bug_hunt symptoms 1            # 用当前代码重新训练 3 个种子，画指标曲线
    python -m rl_algorithms_lab.bug_hunt inspect 1             # 看算法内部：默认种子 1，第 3、30、90 次更新
    python -m rl_algorithms_lab.bug_hunt inspect 1 --seed 0 --at 5,20,60
"""
import argparse

from .harness import CASES, INSIDE, INSPECT_SEED, SNAPSHOTS, SYMPTOMS, check, inspect_case, symptoms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("list", "check", "symptoms", "inspect"), default="list")
    parser.add_argument("case", nargs="?", default=None, help="case 编号；check 也可以写 all")
    parser.add_argument("--seed", type=int, default=INSPECT_SEED, help="inspect 用的种子")
    parser.add_argument("--at", default=",".join(map(str, SNAPSHOTS)),
                        help="inspect 查看第几次更新，逗号分隔，例如 3,30,90")
    args = parser.parse_args()
    if args.command == "list" or args.case is None:
        print("Bug Hunt · 第 1 轮（规则见 rl_algorithms_lab/bug_hunt/README.md）")
        for n, name in CASES.items():
            print(f"  case {n}  {name:16s} 症状图 {SYMPTOMS / f'case{n}.png'}")
            print(f"  {'':24s} 内部视图 {INSIDE / f'case{n}.png'}")
        print(f"  正常版本的内部视图：{INSIDE / 'healthy.png'}")
        return
    if args.command == "check" and args.case == "all":
        results = [check(n) for n in CASES]
        print(f"\n已修好 {sum(results)} / {len(results)} 个 case")
        return
    n = int(args.case)
    if args.command == "check":
        check(n)
    elif args.command == "symptoms":
        symptoms(n)
    else:
        at = tuple(sorted({int(x) for x in args.at.split(",") if x.strip()}))
        if not at or min(at) < 1:
            parser.error("--at 需要是正整数，例如 3,30,90")
        inspect_case(n, args.seed, at)


if __name__ == "__main__":
    main()
