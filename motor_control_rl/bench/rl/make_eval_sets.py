"""可信种子 manifest；不生成波形，不向策略导出此文件。"""
import argparse
import hashlib
import hmac
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "env")]
sys.dont_write_bytecode = True
FAMILIES = ("F-TUN", "F-DES", "F-EST")
STARTS = {"dev":10**9, "test":2*10**9, "ood":3*10**9}


def fingerprint():
    from tasks.generators.common import reference_secret
    return hmac.new(reference_secret(), b"fingerprint", hashlib.sha256).hexdigest()[:16]


def validate(manifest, train_seeds=()):
    from tasks.generators.common import VERSION
    if manifest["namespace"] != VERSION:
        raise ValueError("命名空间不匹配")
    if manifest["split"] not in STARTS:
        raise ValueError("非法分区")
    if manifest["key_kind"] not in ("test-key", "trusted-key"):
        raise ValueError("非法密钥标签")
    if len(manifest["key_fingerprint"]) != 16:
        raise ValueError("非法指纹")
    seen = set()
    train = set(train_seeds)
    if any(type(s) is not int or not 0 <= s < 10**9 for s in train):
        raise ValueError("训练种子越界")
    for row in manifest["samples"]:
        seed, split = row["seed"], row["split"]
        if split != manifest["split"] or split not in STARTS:
            raise ValueError("分区不匹配")
        if type(seed) is not int or not STARTS[split] <= seed < STARTS[split]+10**9 or seed in train:
            raise ValueError("评测与训练段重叠或种子越界")
        if row["family"] not in FAMILIES or type(row["difficulty"]) is not int or not 1 <= row["difficulty"] <= 5:
            raise ValueError("非法族/难度")
        key = (row["family"], row["difficulty"], seed)
        if key in seen:
            raise ValueError("重复任务")
        seen.add(key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "rl/eval_sets")
    parser.add_argument("--key-kind", choices=("test-key", "trusted-key"), default="test-key")
    args = parser.parse_args()
    if not os.environ.get("R2_SECRET_PATH"):
        parser.error("必须显式设置 R2_SECRET_PATH")
    if args.key_kind == "trusted-key" and os.environ.get("R2_REQUIRE_SECRET") != "1":
        parser.error("正式版要求 R2_REQUIRE_SECRET=1")
    from tasks.generators.common import VERSION, sample_seeds
    args.out.mkdir(parents=True, exist_ok=True)
    for split, count in (("dev",20), ("test",40), ("ood",20)):
        samples = [dict(family=f, difficulty=d, seed=s, split=split)
                   for f in FAMILIES for d in range(1,6)
                   for s in sample_seeds(split,f,d,count)]
        manifest = dict(namespace=VERSION, key_kind=args.key_kind, key_fingerprint=fingerprint(),
                        split=split, per_cell=count, samples=samples)
        validate(manifest)
        (args.out / (split+".json")).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        print(split, len(samples), args.key_kind, manifest["key_fingerprint"])


if __name__ == "__main__":
    main()
