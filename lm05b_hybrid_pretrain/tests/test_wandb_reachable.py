"""wandb_mode=auto must log offline when the wandb API refuses this machine (an AutoDL instance got 403)."""
import io
import urllib.error

import pytest

from lm05b import train_utils


class _Ok(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("outcome, expected", [
    ("ok", True),
    (404, True),    # the server answered: reachable
    (403, False),   # refused, as api.wandb.ai answered from the AutoDL instance
    (407, False),
    (503, False),
    ("timeout", False),
])
def test_wandb_reachable(monkeypatch, outcome, expected):
    def fake_urlopen(req, timeout=None):
        if outcome == "ok":
            return _Ok(b"ok")
        if outcome == "timeout":
            raise urllib.error.URLError(TimeoutError("timed out"))
        raise urllib.error.HTTPError(req.full_url, outcome, "x", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert train_utils.wandb_reachable(timeout=0.1) is expected


def test_wandb_reachable_uses_base_url(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        return _Ok(b"ok")

    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.org/")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert train_utils.wandb_reachable(timeout=0.1)
    assert seen["url"] == "https://wandb.example.org/healthz"
