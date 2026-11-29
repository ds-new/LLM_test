"""Test bootstrap.

The cloud has no torch/httpx. slime.utils.types (the real Sample class) imports both at module
level but only *uses* torch for tensor-valued fields (top-p replay, routed experts), which our hooks
never set. We therefore install minimal stand-in modules *only if the real ones are missing*, so the
same tests run unchanged on the machine against real torch.
"""

import os
import sqlite3
import sys
import types

sys.dont_write_bytecode = True  # never write __pycache__ into the (read-only for us) slime checkout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLIME = os.environ.get("SLIME_DIR", "/home/claude/arl/slime")
for p in (ROOT, HERE, SLIME):
    if p not in sys.path:
        sys.path.insert(0, p)


def _install_torch_stub():
    try:
        import torch  # noqa: F401

        return
    except ModuleNotFoundError:
        pass
    t = types.ModuleType("torch")
    t.__sqlrl_stub__ = True

    class Tensor:  # never instantiated by our code paths
        pass

    class dtype:
        def __init__(self, name):
            self.name = name

    class Size(tuple):
        pass

    t.Tensor, t.dtype, t.Size = Tensor, dtype, Size
    for n in ("int32", "int64", "long", "int", "float32", "float", "bfloat16", "uint8", "bool"):
        setattr(t, n, dtype(n))
    t.is_tensor = lambda x: isinstance(x, Tensor)

    def _unavailable(*a, **k):
        raise RuntimeError("torch stub: tensor ops are not available in the cloud test environment")

    for n in ("as_tensor", "tensor", "cat", "empty", "zeros", "ones", "ones_like", "zeros_like", "stack"):
        setattr(t, n, _unavailable)
    sys.modules["torch"] = t


def _install_httpx_stub():
    try:
        import httpx  # noqa: F401

        return
    except ModuleNotFoundError:
        pass
    h = types.ModuleType("httpx")
    for n in ("AsyncClient", "AsyncBaseTransport", "AsyncHTTPTransport", "Limits", "Timeout", "HTTPStatusError"):
        setattr(h, n, type(n, (Exception,) if n.endswith("Error") else (), {}))
    sys.modules["httpx"] = h


_install_torch_stub()
_install_httpx_stub()

import pytest  # noqa: E402


def make_toy_dbs(root):
    """Two tiny Spider-layout databases: <root>/<db_id>/<db_id>.sqlite."""
    paths = {}
    d = os.path.join(root, "concert")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "concert.sqlite")
    c = sqlite3.connect(p)
    c.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, concert_name TEXT, singer_id INTEGER, year INTEGER,
                              FOREIGN KEY (singer_id) REFERENCES singer(singer_id));
        INSERT INTO singer VALUES (1,'Joe','France',52),(2,'Timbaland','United States',32),(3,'Justin','France',29),
                                  (4,'Rose','Netherlands',41),(5,'John','United States',43),(6,'Tribal','France',25);
        INSERT INTO concert VALUES (1,'Auditions',1,2014),(2,'Super bootcamp',2,2014),(3,'Home Visits',2,2015),
                                   (4,'Week 1',3,2014),(5,'Week 1',4,2015),(6,'Week 2',5,2015);
        """
    )
    c.commit()
    c.close()
    paths["concert"] = p

    d = os.path.join(root, "big")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "big.sqlite")
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT, w REAL)")
    c.executemany("INSERT INTO t VALUES (?,?,?)", [(i, "x" * (i % 50), i / 7) for i in range(20000)])
    c.execute("CREATE TABLE empty_t (id INTEGER)")
    c.commit()
    c.close()
    paths["big"] = p
    return paths


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("dbs"))
    make_toy_dbs(root)
    return root


@pytest.fixture(scope="session")
def toy_dbs(toy_root):
    return {k: os.path.join(toy_root, k, f"{k}.sqlite") for k in ("concert", "big")}
