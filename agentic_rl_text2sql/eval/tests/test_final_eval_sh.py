"""final_eval.sh DRY mode: prints conversion / SGLang / eval commands, honours skip + test gating."""
import json
import os
import subprocess

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_SCRIPTS = os.environ.get("SCRIPTS_DIR", os.path.join(os.path.dirname(KIT), "env"))


def _tree(tmp_path):
    root = tmp_path / "arl"
    for d in ("data/spider_clean", "models/Qwen3-4B-Instruct-2507", "sqlrl", "ckpt/sqlrl_A_s1234/dist/iter_0000029",
              "state/eval"):
        (root / d).mkdir(parents=True)
    for f in ("val_nonempty.jsonl", "dev.jsonl", "test.jsonl"):
        (root / "data/spider_clean" / f).write_text("{}\n")
    (root / "models/Qwen3-4B-Instruct-2507/config.json").write_text("{}")
    (root / "sqlrl/generate_sql.py").write_text("")
    (root / "ckpt/sqlrl_A_s1234/sqlrl_config.yaml").write_text('sqlrl_group: "A"\n')
    (root / "ckpt/sqlrl_A_s1234/dist/iter_0000029/.metadata").write_text("")
    return root


def _run(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SGL_", "SQLRL_YAML", "LIMIT", "CONC"))}
    env.update(ARL_ROOT=str(root), SCRIPTS_DIR=ENV_SCRIPTS, KIT=KIT)
    return subprocess.run(["bash", os.path.join(KIT, "final_eval.sh"), *args], env=env, capture_output=True, text=True)


def test_dry_prints_pipeline(tmp_path):
    root = _tree(tmp_path)
    base = root / "models/Qwen3-4B-Instruct-2507"
    it = root / "ckpt/sqlrl_A_s1234/dist/iter_0000029"
    p = _run(root, "--dry", f"base={base}", f"A_it29={it}", f"B_it149={root}/ckpt/sqlrl_B_s1234/dist/iter_0000149")
    assert p.returncode == 0, p.stderr + p.stdout
    o = p.stdout
    assert o.count("dist2hf.py") == 2 and o.count("check_convert.py") == 2       # only the two dist models
    assert o.count("sglang.launch_server") == 3 and "--enable-deterministic-inference" in o
    assert "--dp-size 2" in o and "--port 30100" in o
    assert o.count("final_eval_run.py") == 6 and "test.jsonl" not in o            # val+dev only
    assert f"--model-path {base} " in o and "tmp/A_it29_hf" in o
    assert o.count("rm -rf") == 2                                                   # converted dirs removed
    code = [l for l in open(os.path.join(KIT, "final_eval.sh")) if not l.lstrip().startswith("#")]
    assert not any("pkill" in l or "ray stop" in l for l in code)


def test_test_set_gating_and_skip(tmp_path):
    root = _tree(tmp_path)
    base = root / "models/Qwen3-4B-Instruct-2507"
    p = _run(root, "--dry", "--sets", "dev,test", f"base={base}")
    assert p.returncode == 2 and "requires --with-test" in p.stderr
    out = root / "eval/final"
    for s in ("val", "dev"):
        (out / "base" / s).mkdir(parents=True)
        (out / "base" / s / "summary.json").write_text(json.dumps({}))
    p = _run(root, "--dry", f"base={base}")
    assert p.returncode == 0 and "all sets done -> skip" in p.stdout and "launch_server" not in p.stdout
    p = _run(root, "--dry", "--with-test", f"base={base}")
    assert p.returncode == 0 and p.stdout.count("final_eval_run.py") == 1 and "test.jsonl" in p.stdout


def test_rejects_unknown_model_path(tmp_path):
    root = _tree(tmp_path)
    p = _run(root, "--dry", f"x={tmp_path}/nope")
    assert p.returncode == 2 and "neither an HF dir" in p.stderr
