import os

import torch

from conftest import tiny_cfg
from lm05b.model.model import LM
from lm05b.train_utils import list_checkpoints, resumable, save_checkpoint


class _Optim:
    def state_dict(self):
        return {"x": torch.zeros(4)}


class _Json:  # loader / zclip state goes into meta.json
    def state_dict(self):
        return {"step": 0}


def test_keep_optim_strips_older_checkpoints(tmp_path):
    model, opt, js = LM(tiny_cfg()), _Optim(), _Json()
    run = str(tmp_path / "run")
    for step in (100, 200, 300, 400, 500):
        save_checkpoint(run, step, model, opt, js, js, {}, keep_last=4, keep_every=0, keep_optim=1)
    ckpts = list_checkpoints(run)
    assert [os.path.basename(p) for p in ckpts] == ["step_00000200", "step_00000300", "step_00000400", "step_00000500"]
    assert [resumable(p) for p in ckpts] == [False, False, False, True]
    assert all(os.path.exists(os.path.join(p, "model.pt")) for p in ckpts)   # still usable for averaging


def test_default_keeps_optimizer_everywhere(tmp_path):
    model, opt, js = LM(tiny_cfg()), _Optim(), _Json()
    run = str(tmp_path / "run")
    for step in (1, 2, 3):
        save_checkpoint(run, step, model, opt, js, js, {}, keep_last=2, keep_every=0)
    assert [resumable(p) for p in list_checkpoints(run)] == [True, True]
