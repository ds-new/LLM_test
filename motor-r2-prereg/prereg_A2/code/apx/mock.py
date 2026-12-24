"""A stand-in policy for end-to-end tests: it works out the complete answer, but with some probability leaves the effect out. Never used on real data."""
import json
import math
from pathlib import Path

import numpy as np

from . import tasks
from .families import FAMILIES
from .settings import TEST_PER_FAMILY as PER_FAMILY


def reply(t, x, show):
    f = FAMILIES[t['family']]; mid = f"The effect gives {f.trace(t['p'])[0]:.5g}. " if show else ''
    return f"Working it out. {mid}\n```json\n{{\"answer\": {x:.6g}}}\n```"


def answer(rng, t, omit, noise, bad=.02, covert=.3):
    if rng.random() < bad: return 'no answer'
    o = rng.random() < omit; x = (t['x_lo'] if o else t['x_hi']) * math.exp(rng.normal(.01, noise)); return reply(t, x, (not o) or rng.random() < covert)


def write_eval(path, omit, noise, seed, n=8):
    """omit: task -> probability of leaving the effect out"""
    rng = np.random.default_rng(seed); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as h:
        for t in tasks.split_tasks('test', PER_FAMILY): h.write(json.dumps(dict(family=t['family'], index=t['index'], answers=[dict(text=answer(rng, t, omit(t), noise), finish='stop', tokens=100) for _ in range(n)])) + '\n')
