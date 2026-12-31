"""可信调度器：策略仅接收 public；进程池判分；逐题持久化。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "env")]
sys.dont_write_bytecode = True

from rl.harness import numpy_compat  # noqa: F401  R6：最早处安装 numpy<2 兼容
from rl.harness.prompt import render_prompt, TEMPLATE_VERSION
from rl.harness.parse import strict_submission as extract_submission, PARSER_VERSION
from rl.harness.runtime import configure
from rl.harness.stats import summarize, markdown
from rl.make_eval_sets import validate, fingerprint
from rl.harness.signing import results_key, sign, verify, chain_digest, canonical


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def uid(row):
    return digest(row)


def evaluate_one(row, options):
    from tasks.generators import GENERATORS, estimation
    from tasks.generators.common import rng
    from verifiers.generated import score
    from rl.harness.mock import respond
    from rl.harness.client import complete
    generation = dict(l3_calls=0, cost_cpu_s=0.)
    cache_hit = True
    if row["family"] == "F-EST":
        _, key = rng(row["family"],row["seed"],row["difficulty"])
        cache_hit = (estimation.CACHE / (key+".json")).exists()
    task = GENERATORS[row["family"]](row["seed"],row["difficulty"])
    if not cache_hit:
        costs = [json.loads(line) for line in estimation.COST.read_text().splitlines()]
        audit = next(c for c in reversed(costs) if c["key"] == key)
        generation = dict(l3_calls=audit["l3_calls"],cost_cpu_s=audit["cpu_s"])
    public = task["public"]
    prompt = render_prompt(public)
    # 随机策略种子来自公开提示哈希，不传可信评测种子。
    policy_seed = int(digest(prompt)[:16],16) ^ options["policy_seed"]
    finish_reason = None
    if options["policy"] == "openai":
        completion = complete(prompt, temperature=options["temperature"],max_tokens=options["max_tokens"],
                       timeout=options["timeout"],retries=options["retries"])[0]
        raw, finish_reason = completion["content"], completion["finish_reason"]
    else:
        raw = respond(public,options["policy"],policy_seed)
    extracted, parsed, reason = extract_submission(raw, finish_reason=finish_reason)
    # 不重新序列化 parsed：重复键/非有限常量必须由原始文本入口拒绝。
    scores = {level:score(task, extracted if extracted is not None else "", level) for level in options["levels"]}
    return dict(uid=uid(row),family=row["family"],difficulty=row["difficulty"],split=row["split"],seed=row["seed"],
                prompt_hash=digest(prompt),raw_output=raw,finish_reason=finish_reason,extracted_text=extracted,
                parsed=parsed,parse_reason=reason,scores=scores,generation=generation,
                format_error=any(s["status"]=="rejected_input" for s in scores.values()),
                consistency={l:s.get("consistency") for l,s in scores.items() if "consistency" in s})


# D10：评测身份只绑定 harness、生成器、判分器、env 代码（含 L3 的 vendor C 源码与配置）与评测配置；
# 不绑定 rl/autodl、rl/tools 与 tests，热修训练代码不会使已完成的评测作废。
EVAL_HARNESS_GLOBS = ("rl/__init__.py", "rl/make_eval_sets.py", "rl/harness/*.py")
EVAL_ENV_FILES = (
    "vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_control.h",
    "vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_isr_adapter.h",
    "vendor/pmsm_svpwm_native/configuration.json",
    "vendor/pmsm_svpwm_native/tools/generated_parameters.h",
    "vendor/pmsm_svpwm_native/tools/c_api.c",
    "vendor/pmsm_m1/tools/native_sim.c",
)


def source_manifest(root=None):
    root = ROOT if root is None else Path(root)
    frozen = json.loads((root/"FREEZE_R2M1_v5.json").read_text())["sha256"]
    allowed = ("tasks/generators/", "verifiers/generated/", "env/fidelity/", "env/pmsm_env/")
    for name, expected in frozen.items():
        if not name.startswith(allowed):
            continue
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError("冻结文件哈希不符："+name)
    harness = {}
    for pattern in EVAL_HARNESS_GLOBS:
        for p in sorted(root.glob(pattern)):
            harness[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    env_code = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in EVAL_ENV_FILES}
    return dict(freeze_sha256=hashlib.sha256((root/"FREEZE_R2M1_v5.json").read_bytes()).hexdigest(),
                harness=harness, env_code=env_code)


def read_completed(path, manifest_hash, key):
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n")+1
    def unique_pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("结果签名校验失败：重复 JSON 键")
            obj[key] = value
        return obj
    rows = []
    previous = None
    for line in data[:end].splitlines():
        try:
            record = json.loads(line, object_pairs_hook=unique_pairs)
            verify(record, manifest_hash, key, previous)
        except (ValueError, TypeError) as exc:
            raise ValueError("结果签名校验失败；拒绝续跑") from exc
        rows.append(record)
        previous = record["sig"]
    if end != len(data):
        # 完整 JSON 即使缺换行也必须验签；真正的中断半行保留审计副本。
        try:
            tail = json.loads(data[end:], object_pairs_hook=unique_pairs)
        except json.JSONDecodeError:
            path.with_suffix(".interrupted").write_bytes(data[end:])
            with path.open("r+b") as stream:
                stream.truncate(end)
        else:
            verify(tail, manifest_hash, key, previous)
            rows.append(tail)
            with path.open("ab") as stream:
                stream.write(b"\n")
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("检查点含重复 uid")
    return rows


def run(eval_set, out, options, workers=1, limit_per_cell=None):
    if workers < 1 or not options["levels"] or any(l not in ("L1","L2","L3") for l in options["levels"]):
        raise ValueError("非法 workers/levels")
    configure()
    manifest = json.loads(Path(eval_set).read_text())
    validate(manifest)
    if manifest["key_fingerprint"] != fingerprint():
        raise ValueError("评测集密钥指纹不符；不得跨密钥续跑")
    if manifest["key_kind"] == "trusted-key" and os.environ.get("R2_REQUIRE_SECRET") != "1":
        raise ValueError("正式评测要求 R2_REQUIRE_SECRET=1")
    samples = manifest["samples"]
    if limit_per_cell is not None:
        if limit_per_cell < 1:
            raise ValueError("limit 必须为正")
        counts, selected = {}, []
        for row in samples:
            cell = (row["family"],row["difficulty"],row["split"])
            counts[cell] = counts.get(cell,0)+1
            if counts[cell] <= limit_per_cell:
                selected.append(row)
        samples = selected
    config = dict(eval_set_hash=digest(manifest),key_kind=manifest["key_kind"],
                  key_fingerprint=manifest["key_fingerprint"],template=TEMPLATE_VERSION,parser_version=PARSER_VERSION,
                  options=options,limit_per_cell=limit_per_cell,sources=source_manifest())
    # 不保存服务地址/密钥/模型字符串；哈希绑定端点和模型，防止续跑混用。
    if options["policy"] == "openai":
        from rl.autodl.eval_identity import from_environment
        config["evaluation_identity"] = from_environment()
        config["endpoint_model_hash"] = digest([os.environ["OPENAI_BASE_URL"],os.environ["OPENAI_MODEL"]])
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = out/"manifest.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("运行配置/源码变化；请使用新输出目录")
        else:
            config_path.write_text(dumps(config)+"\n")
        manifest_hash = hashlib.sha256(canonical(config)).hexdigest()
        key = results_key()
        rows = read_completed(out/"samples.jsonl", manifest_hash, key)
        done = {r["uid"] for r in rows}
        expected = {uid(r) for r in samples}
        if not done <= expected:
            raise ValueError("检查点含不属于此评测集的样本")
        pending = [r for r in samples if uid(r) not in done]
        if pending:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                                     initializer=configure) as pool, (out/"samples.jsonl").open("a") as stream:
                futures = [pool.submit(evaluate_one,row,options) for row in pending]
                for future in as_completed(futures):
                    result = sign(future.result(), manifest_hash, key, rows[-1]["sig"] if rows else None)
                    stream.write(dumps(result)+"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    rows.append(result)
        signature_chain = chain_digest(rows)
        rows.sort(key=lambda r:r["uid"])
        summary = summarize(rows)
        summary.update(key_kind=manifest["key_kind"],key_fingerprint=manifest["key_fingerprint"],
                       policy=options["policy"],completed=len(rows),expected=len(samples),
                       run_manifest_hash=manifest_hash, signature_chain_sha256=signature_chain)
        for name, text in (("summary.json",dumps(summary)+"\n"),("summary.md",markdown(summary))):
            temporary = out/(name+".tmp")
            temporary.write_text(text)
            temporary.replace(out/name)
        return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-set",type=Path,required=True)
    p.add_argument("--policy",choices=("classical","default","random","linear","mock_bad","openai"),required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--levels",default="L1,L3")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit-per-cell",type=int)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--max-tokens",type=int,default=2048)
    p.add_argument("--timeout",type=float,default=60.)
    p.add_argument("--retries",type=int,default=2)
    p.add_argument("--policy-seed",type=int,default=0)
    args = vars(p.parse_args())
    options = {key:args[key] for key in ("policy","temperature","max_tokens","timeout","retries","policy_seed")}
    options["levels"] = list(dict.fromkeys(args["levels"].split(",")))
    result = run(args["eval_set"],args["out"],options,args["workers"],args["limit_per_cell"])
    print(dumps(result))


if __name__ == "__main__":
    main()
