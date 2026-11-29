import os
import subprocess

import pytest

from sqlrl_config import SQLRLConfig

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_SCRIPTS_CANDIDATES = [os.environ.get("SQLRL_SCRIPTS_DIR", ""), "/root/autodl-tmp/arl/scripts/env", "/home/claude/arl/work/env"]
SCRIPTS_DIR = next((d for d in _SCRIPTS_CANDIDATES if d and os.path.isfile(os.path.join(d, "slime_launch_lib.sh"))), None)
SLIME_DIR = os.environ.get("SLIME_DIR") or next(
    (d for d in ("/root/arl_env/src/slime", "/home/claude/arl/slime") if os.path.isdir(d)), "/home/claude/arl/slime")
needs_lib = pytest.mark.skipif(SCRIPTS_DIR is None, reason="slime_launch_lib.sh (env agent) not found")


def _dry(tmp_path, **env):
    e = dict(os.environ, DRY="1", ARL_ROOT=str(tmp_path), SCRIPTS_DIR=SCRIPTS_DIR, SLIME_DIR=SLIME_DIR, **env)
    return subprocess.run(["bash", os.path.join(HERE, "run_sql_rl.sh")], env=e, capture_output=True, text=True, check=True).stdout


def _yaml_kv(path):
    out = {}
    for line in open(path):
        k, v = line.split(":", 1)
        v = v.strip().strip('"')
        out[k.strip()] = v
    return out


@needs_lib
def test_groups_differ_only_in_reward_group(tmp_path):
    cmds, cfgs = {}, {}
    for g in "ABC":
        out = _dry(tmp_path, GROUP=g, RUN_NAME="r")  # same RUN_NAME -> identical paths
        cmds[g] = out.strip().splitlines()[-1]
        cfgs[g] = _yaml_kv(os.path.join(tmp_path, "ckpt", "r", "sqlrl_config.yaml"))
    assert cmds["A"] == cmds["B"] == cmds["C"]
    diff = {k for k in cfgs["A"] if not (cfgs["A"][k] == cfgs["B"][k] == cfgs["C"][k])}
    assert diff == {"sqlrl_group"}


@needs_lib
def test_script_yaml_matches_code_defaults(tmp_path):
    _dry(tmp_path, GROUP="A", RUN_NAME="r")
    kv = _yaml_kv(os.path.join(tmp_path, "ckpt", "r", "sqlrl_config.yaml"))
    args = type("A", (), {k: v for k, v in kv.items()})()
    cfg = SQLRLConfig.from_args(args)
    d = SQLRLConfig(group="A", db_root=cfg.db_root)
    for f in ("max_turns", "r_correct", "r_wrong", "r_nosubmit", "b_exec", "b_phi", "c_lambda", "c_gamma",
              "adv_norm", "std_floor", "segment", "score_max_rows", "sql_timeout_s"):
        assert getattr(cfg, f) == getattr(d, f), f


def test_no_dangerous_commands():
    src = open(os.path.join(HERE, "run_sql_rl.sh")).read()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert "pkill -9" not in code and "ray stop" not in code and "wandb" not in code
    assert "killall" not in code and "pkill -f python" not in code


@needs_lib
def test_dry_command_follows_launch_conventions(tmp_path):
    out = _dry(tmp_path, GROUP="C", RUN_NAME="r")
    cmd = out.strip().splitlines()[-1]
    assert "--attention-backend auto" in cmd and "flash" not in cmd
    assert "--no-save-optim" in cmd and "--no-save-rng" in cmd
    assert "--use-wandb" not in cmd and "--use-tensorboard" in cmd
    assert "spider_clean/train_nonempty.jsonl" in cmd and "spider_clean/val_nonempty.jsonl" in cmd
    for hook in ("generate_sql.generate", "rewards.reward_sql", "rewards.reward_post_process", "rewards.rollout_log"):
        assert hook in cmd
    assert "--apply-chat-template" not in cmd
    assert "--global-batch-size 256" in cmd  # 32 prompts x 8 trajectories (rollouts, not segments)
    # every path lives under ARL_ROOT (data disk on the machine) except the slime sources
    assert str(tmp_path) + "/ckpt/r/dist" in cmd
    assert os.path.isfile(os.path.join(tmp_path, "ckpt", "r", "command.txt"))
    pyp = [l for l in out.splitlines() if l.startswith("PYTHONPATH=")][0]
    assert HERE in pyp.split("=", 1)[1].split(":")
