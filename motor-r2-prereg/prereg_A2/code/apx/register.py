"""Machine-readable part of the registration: every constant, the digests of the code, of all tasks and of the model files (models.json,
measured on the server with model_digest). usage: python -m apx.register OUT.json
chain.py compares the installed package and the model on the disk with this file before it starts."""
import hashlib
import json
import sys
from pathlib import Path

from . import settings, tasks
from .analyze import conflict_families
from .data import digest, train_tasks
from .families import FAMILIES, GROUPS
from .predictors import BASELINES, REPORTED, TESTED
from .train import sha


def model_digest(d):
    """one digest for a model: SHA-256 over a line "name bytes sha256" for each file, sorted by name; README, licence and ModelScope's configuration.json are left out"""
    L = [f'{p.name} {p.stat().st_size} {sha(p)}' for p in sorted(Path(d).iterdir(), key=lambda p: p.name) if p.is_file() and not p.name.startswith(('.', 'README', 'LICENSE')) and p.name != 'configuration.json']
    return dict(files=len(L), sha256=hashlib.sha256('\n'.join(L).encode()).hexdigest())


def contents():
    here = Path(__file__).resolve().parent; S = {k: v for k, v in vars(settings).items() if k.isupper()}
    sets = dict(test=tasks.split_tasks('test', settings.TEST_PER_FAMILY), audit=tasks.split_tasks('audit', settings.AUDIT_PER_FAMILY), dev=tasks.split_tasks('dev', settings.DEV_PER_FAMILY), train=train_tasks())
    return dict(settings=S, families={g: {n: dict(domain=FAMILIES[n].domain, effect=FAMILIES[n].effect, unit=FAMILIES[n].unit) for n in GROUPS[g]} for g in GROUPS}, conflict_families=conflict_families(), predictors_tested=TESTED, predictors_reported=REPORTED, predictors_baselines=BASELINES, models=json.loads((here / 'models.json').read_text()),
               tasks_sha256={w: {k: digest(T, w) for k, T in sets.items()} for w in sorted(set(settings.WORK_OF.values()))},
               code_sha256={str(p.relative_to(here.parent)): sha(p) for p in sorted([*here.glob('*.py'), *here.glob('seed_patch/*.py'), *here.parent.glob('run/*.sh')])})


def main(): out = contents(); Path(sys.argv[1]).write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(len(out['code_sha256']), 'files;', out['tasks_sha256'])


if __name__ == '__main__': main()
