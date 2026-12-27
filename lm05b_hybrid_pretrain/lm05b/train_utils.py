"""Distributed setup, checkpointing, logging and evaluation helpers shared by train.py and the tools."""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time
from typing import Optional

import torch
import torch.distributed as dist

from .config import ModelConfig, load_model_config, to_dict
from .model.model import LM


# ============================================================================ distributed
def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
        return rank, world, local, torch.device("cuda", local)
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return 0, 1, 0, dev


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def barrier():
    if dist.is_initialized():
        dist.barrier()


def print0(*a, **k):
    if is_main():
        print(*a, **k, flush=True)


# ============================================================================ checkpoints
def ckpt_dir(run_dir: str) -> str:
    return os.path.join(run_dir, "ckpt")


def list_checkpoints(run_dir: str) -> list[str]:
    paths = sorted(glob.glob(os.path.join(ckpt_dir(run_dir), "step_*")))
    return [p for p in paths if os.path.exists(os.path.join(p, "DONE"))]


def is_kept(path: str) -> bool:
    """A checkpoint with a KEEP file is never pruned and keeps optim.pt (stage-1 branch points, see keep_ckpt)."""
    return os.path.exists(os.path.join(path, "KEEP"))


def save_checkpoint(run_dir: str, step: int, model: LM, optim, loader, zclip, extra: dict,
                    keep_last: int, keep_every: int, keep_optim: int = 0):
    """Rank 0 writes weights / optimizer / data cursors to step_XXXXXXXX/, then a DONE marker (atomic).
    keep_optim > 0 deletes optim.pt from all but the newest `keep_optim` checkpoints: the older ones stay usable
    for averaging and evaluation (model.pt) at less than half the size, but cannot be resumed from.
    Checkpoints marked KEEP are left whole by both rules."""
    if not is_main():
        return
    d = os.path.join(ckpt_dir(run_dir), f"step_{step:08d}")
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(tmp, "model.pt"))
    torch.save(optim.state_dict(), os.path.join(tmp, "optim.pt"))
    meta = {"step": step, "loader": loader.state_dict(), "zclip": zclip.state_dict(),
            "model_config": to_dict(model.cfg), **extra}
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    open(os.path.join(d, "DONE"), "w").close()
    # retention: keep the last `keep_last`, plus every `keep_every`-step milestone
    ckpts = list_checkpoints(run_dir)
    for p in ckpts[:-keep_last] if keep_last > 0 else []:
        s = int(os.path.basename(p).split("_")[1])
        if (keep_every > 0 and s % keep_every == 0) or is_kept(p):
            continue
        shutil.rmtree(p, ignore_errors=True)
    if keep_optim > 0:
        for p in list_checkpoints(run_dir)[:-keep_optim]:
            o = os.path.join(p, "optim.pt")
            if os.path.exists(o) and not is_kept(p):
                os.remove(o)


def resumable(path: str) -> bool:
    return os.path.exists(os.path.join(path, "optim.pt"))


def load_model_from_checkpoint(path: str, map_location="cpu") -> tuple[LM, ModelConfig]:
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    cfg = load_model_config(meta["model_config"])
    model = LM(cfg)
    sd = torch.load(os.path.join(path, "model.pt"), map_location=map_location, weights_only=True)
    model.load_state_dict(sd)
    return model, cfg


# ============================================================================ logging
WANDB_BLOCKED = {401, 403, 407, 451}


def wandb_reachable(timeout: float = 8.0) -> bool:
    """Whether the wandb API answers from this machine. Some networks answer api.wandb.ai with 403 (an AutoDL
    instance did, 2026-12-25); wandb_mode=auto then logs offline from the start instead of failing in wandb.init."""
    import urllib.error
    import urllib.request

    base = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").rstrip("/")
    try:
        with urllib.request.urlopen(urllib.request.Request(base + "/healthz", method="GET"), timeout=timeout):
            return True
    except urllib.error.HTTPError as e:  # the server answered: only an access refusal or a server error counts as down
        return e.code not in WANDB_BLOCKED and e.code < 500
    except Exception:
        return False


class Logger:
    def __init__(self, run_dir: str, project: str, run_name: str, config: dict, mode: str, entity: Optional[str]):
        self.run_dir = run_dir
        self.wandb = None
        self.jsonl = None
        if not is_main():
            return
        os.makedirs(run_dir, exist_ok=True)
        self.jsonl = open(os.path.join(run_dir, "metrics.jsonl"), "a")
        if mode == "disabled":
            print0("[log] wandb disabled; metrics go to metrics.jsonl only")
            return
        try:
            import wandb
        except ImportError as e:  # wandb is mandatory for watchable runs
            raise SystemExit("wandb is required for training runs: pip install wandb  (or set wandb_mode=disabled)") from e
        auto = mode == "auto"
        if auto:
            env_mode = os.environ.get("WANDB_MODE", "").strip().lower()
            if env_mode in ("online", "offline", "disabled"):
                mode = env_mode
            else:
                has_key = bool(os.environ.get("WANDB_API_KEY")) or os.path.exists(os.path.expanduser("~/.netrc"))
                mode = "online" if has_key and wandb_reachable() else "offline"
            if mode == "disabled":
                print0("[log] wandb disabled by WANDB_MODE; metrics go to metrics.jsonl only")
                return
        os.environ.setdefault("WANDB_DIR", run_dir)
        rid_file = os.path.join(run_dir, "wandb_run_id.txt")
        rid = open(rid_file).read().strip() if os.path.exists(rid_file) else wandb.util.generate_id()
        with open(rid_file, "w") as f:
            f.write(rid)
        try:
            self.wandb = wandb.init(project=project, name=run_name, id=rid, resume="allow", config=config,
                                    mode=mode, entity=entity, dir=run_dir)
        except Exception as e:
            if not (auto and mode == "online"):
                raise
            # a network hiccup at start must not kill a multi-day run: log offline, `wandb sync` the run later
            print0(f"[log] wandb online init failed ({e!r}); falling back to offline")
            mode = "offline"
            try:  # the failed online init keeps the run id registered in the wandb service ("run ID ... is in use")
                wandb.teardown()
            except Exception:
                pass
            self.wandb = wandb.init(project=project, name=run_name, id=rid, resume="allow", config=config,
                                    mode=mode, entity=entity, dir=run_dir)
        print0(f"[log] wandb mode={mode} project={project} run={run_name} id={rid}"
               + ("  (offline: sync later with `wandb sync`)" if mode == "offline" else ""))

    def log(self, metrics: dict, step: int):
        if not is_main():
            return
        rec = {"step": step, "time": time.time(), **metrics}
        self.jsonl.write(json.dumps(rec) + "\n")
        self.jsonl.flush()
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()


# ============================================================================ evaluation
@torch.no_grad()
def evaluate_bpb(model: LM, domains: list[tuple[str, str]], seq_len: int, max_tokens: int, micro_bsz: int,
                 token_bytes: torch.Tensor, device: torch.device, rank: int, world: int,
                 autocast_dtype=torch.bfloat16) -> dict[str, float]:
    """Per-domain validation loss (nats/token) and bits-per-byte; special-token targets are excluded."""
    from .data.loader import val_windows

    was_training = model.training
    model.eval()
    tb = token_bytes.to(device)
    out = {}
    for name, path in domains:
        acc = torch.zeros(3, dtype=torch.float64, device=device)  # nll, bytes, tokens
        for w in val_windows(path, seq_len, max_tokens, rank, world, micro_bsz):
            w = w.to(device, non_blocking=True)
            x, y = w[:, :-1], w[:, 1:]
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=device.type == "cuda"):
                nll = model.token_nll(x, y)
            nb = tb[y]
            keep = nb > 0
            acc[0] += (nll * keep).double().sum()
            acc[1] += nb.double().sum()
            acc[2] += keep.double().sum()
        all_reduce_sum(acc)
        if acc[2] > 0:
            out[f"val/{name}/loss"] = (acc[0] / acc[2]).item()
            out[f"val/{name}/bpb"] = (acc[0] / (math.log(2) * acc[1])).item()
    if out:
        bpbs = [v for k, v in out.items() if k.endswith("/bpb")]
        out["val/mean_bpb"] = sum(bpbs) / len(bpbs)
    model.train(was_training)
    return out
