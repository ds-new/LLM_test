"""arl_eval tests: reuse the framework agent's test bootstrap (stubs, toy DBs, fake SGLang)."""
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
SQLRL = os.environ.get("SQLRL_DIR", os.path.join(os.path.dirname(KIT), "sqlrl"))
SPIDER_EXEC_DIR = os.environ.get("SPIDER_EXEC_DIR", os.path.join(os.path.dirname(KIT), "data"))
for p in (KIT, os.path.join(SQLRL, "tests"), SQLRL, SPIDER_EXEC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

_spec = importlib.util.spec_from_file_location("sqlrl_conftest", os.path.join(SQLRL, "tests", "conftest.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # installs torch/httpx stubs when missing, adds slime to sys.path
toy_root = _mod.toy_root
toy_dbs = _mod.toy_dbs
