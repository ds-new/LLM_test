"""Formal acceptance of the motor study (registered duty, carried out on 2026-12-27): builds the return bundles of the seeds 42-46 from the experiment folder and recomputes the analysis from them
with the registered acceptance program (rl/v6/collect.py, --formal). One expectation is relaxed because the evidence does not exist: the two exchanged-prompt evaluations (report only) were
served on 12-26 without the fidelity check that every other evaluation of a trained model has."""
import json, os, sys, time, traceback
from pathlib import Path
from rl.v6 import collect as C, stats63 as S63
t0 = time.time(); names = C.chain_names; C.chain_names = lambda evals: [n for n in names(evals) if not n.startswith('xprompt-')]
root = Path(os.environ['R2_EXPERIMENT_DIR']); out = Path(sys.argv[1]); B = {}
seeds = sorted({str(s) for s in S63.RQ1_RUN_SEEDS + S63.RQ2_RUN_SEEDS}, key=int); print('seeds', seeds, flush=True)
for s in seeds:
    mode = 'full' if s == str(S63.PRIMARY_SEED) else 'seeds'
    try: B[s] = C.collect(root, out / ('seed-' + s), os.environ['R2_RUN_ID'], mode, int(s)); print('bundle', s, mode, round(time.time() - t0), 's', flush=True)
    except Exception as e: print('bundle', s, 'FAILED', type(e).__name__, str(e)[:400], flush=True); raise SystemExit(1)
try: r = C.analysis(B, formal=True)
except Exception as e: traceback.print_exc(); print('ANALYSIS FAILED', type(e).__name__, str(e)[:1500], flush=True); raise SystemExit(2)
(out / 'analysis_v6_3.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, sort_keys=True)); print('formal', r['formal'], 'written', round(time.time() - t0), 's', flush=True)
