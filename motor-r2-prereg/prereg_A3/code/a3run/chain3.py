"""Unattended execution of Addendum A3 for one model: freeze the predictions, then five runs of the arm "both". The controller of A2 (apx.chain.Chain) does the work; changed are
only the program that trains, the folder, the budget and the list of runs. Nothing of A2 is written to; its frozen decisions, training data and starting-model answers are read.

  predict   frozen predictions of this arm from starting-model data (CPU), with digest and RFC 3161 time stamp; made right after the signature, long before the first run
  runs      smoke test (two steps; every logged reward is recomputed; a second attempt after a failure), then the seeds 42-46, each followed by its evaluation at steps 50, 100, 200
            and 300 (text only, nothing is scored) and by the removal of the adapters of the first three steps; an interrupted run is repeated once with the same seed after the others
            -> DONE_runs. No run starts that would end after the deadline or beyond the budget (TIME_STOP).
  analysis  once, after the registered analysis of A2 and with ten complete runs, or with those that exist when no more can come: a3run.analyze3

usage: python -m a3run.chain3 predict|runs --model 4b --path MODEL_DIR --exp EXP3 --suite EXP2 [--gpus 2]
       python -m a3run.chain3 analysis --exp EXP3 --suite EXP2"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import apx
from apx import chain, tasks
from apx.chain import JobFailed, OutOfTime, Told
from apx.settings import N_ANSWERS, clean_env
from apx.train import sha

from . import guard, settings3 as S

HERE = Path(__file__).resolve().parent
SUITE = Path(apx.__file__).resolve().parent


class Both(chain.Chain):
    def __init__(self, model, path, exp, suite, gpus=2):
        self.model, self.path, self.exp, self.gpus, self.suite = model, str(path), Path(exp), gpus, Path(suite) / model; self.dir = self.exp / model; (self.dir / 'log').mkdir(parents=True, exist_ok=True)
        self.work = chain.WORK_OF[model]; self.data = Path(suite) / f'data_{self.work}'

    def third(self): return False
    def spent(self): return sum(h['hours'] for h in self.hours())
    def left(self): return min(S.MAX_HOURS - self.spent(), (guard.deadline() - time.time()) / 3600)

    def lengths(self):
        """hours of the finished runs of this model in this arm; before the first one: the longest finished run of the same model in A2"""
        def of(hours, folder, names): last = {h['name']: h['hours'] for h in hours if h['model'] == self.model}; return [sum(v for k, v in last.items() if k == r or k.startswith(r + '-')) for r in names if (folder / f'DONE_{r}').exists()]
        f = self.suite.parent / 'hours.jsonl'; return of(self.hours(), self.dir, [f'{a}-{s}' for a, s in S.RUNS]) or of([json.loads(x) for x in f.read_text().splitlines()] if f.exists() else [], self.suite, [f'{a}-{s}' for a, s in chain.RUN_ORDER])

    def run(self, name, jobs, hours=3.):
        """as in A2, with this package on the path"""
        gpu_job = any(g is not None or args[0] == 'a3run.train_both' for args, g in jobs)
        if any(args[0] == 'a3run.train_both' for args, _ in jobs) and self.left() <= 0: raise OutOfTime('budget is used up, or the deadline has passed')
        self.wait_gpus(); P = []; t0 = time.time()
        for i, (args, gpu) in enumerate(jobs):
            env = clean_env(); env.update(PYTHONPATH=f"{SUITE / 'seed_patch'}:{SUITE.parent}:{HERE.parent}", PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', VLLM_USE_FLASHINFER_SAMPLER='0')
            if gpu is not None: env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            log = open(self.dir / 'log' / f'{name}.{i}.log', 'a'); P.append((subprocess.Popen([sys.executable, '-m', *map(str, args)], env=env, cwd=str(HERE.parent), stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log))
        try:
            while (rc := [p.poll() for p, _ in P]) and None in rc and not any(rc):
                if time.time() - t0 > 3600 * hours: raise JobFailed(f'{name}: not finished after {hours:g} h')
                time.sleep(min(2, .05 + (time.time() - t0) / 60))
        finally:
            for p, log in P:
                log.close()
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            if gpu_job: open(self.exp / 'hours.jsonl', 'a').write(json.dumps(dict(model=self.model, name=name, hours=(time.time() - t0) / 3600)) + '\n')
        if any(rc): raise JobFailed(f'{name}: exit codes {rc}, see {self.dir}/log/{name}.*.log')

    def train(self, name, arm, seed, rate, steps, limit):
        if (self.dir / name / 'DONE').exists(): return
        self.run(name, [(['a3run.train_both', '--arm', arm, '--seed', seed, '--lr', rate, '--model', self.path, '--data', self.data, '--run', self.dir / name, '--steps', steps, '--max-response', limit, '--gpus', self.gpus], None)], hours=1 + steps / 12)

    def wandb(self, run):
        """training curves for the owner; same project as A2"""
        try: self.run(f'{run}-wandb', [(['apx.to_wandb', '--run', self.dir / run, '--name', f'a3-{self.model}-{run}', '--out', self.exp / f'wandb/motor-r2-a3-{self.model}-{run}-wandb.tar.gz'], None)])
        except RuntimeError as e: self.note('wandb export failed (training is unaffected):', str(e)[:200])

    # ------------------------------------------------------------
    def decisions(self):
        """learning rate, reply limit and length exactly as frozen for this model in A2"""
        raw = self.suite / 'decisions.json'; reg = json.loads((self.suite / 'registration.json').read_text())
        if sha(raw) != reg['decisions_sha256']: raise SystemExit('refused: the decisions of A2 differ from the frozen ones')
        return json.loads(raw.read_text())

    def verify(self):
        """this package must be the signed one, tasks and model the registered ones; files of the suite that were repaired during A2 are listed, never hidden"""
        ref = json.loads((self.suite.parent / 'A2.json').read_text())
        bad = [f for f, h in ref['code_sha256'].items() if f.startswith('apx/') and (not (SUITE.parent / f).is_file() or sha(SUITE.parent / f) != h)]
        if bad: self.note('files of the suite that differ from its registration (repairs made during A2):', ', '.join(bad)); self.write(f'suite_code_differs_{time.strftime("%m%d_%H%M%S")}.json', bad)
        if chain.VERSION != S.SUITE_VERSION: raise SystemExit('refused: another version of the suite')
        if json.loads((self.data / 'manifest.json').read_text())['train']['sha256'] != ref['tasks_sha256'][self.work]['train']: raise SystemExit('refused: other training tasks than the registered ones')
        have, want = chain.register.model_digest(self.path), ref['models'][self.model]
        if have != {k: want[k] for k in have}: raise SystemExit(f'refused: {self.path} is not the registered model')

    def smoke(self):
        """two steps of training; every reward in the log is recomputed from the reply, and both kinds of accepted answers must have been paid when they occur"""
        d = self.decisions(); self.train('smoke', S.ARM, S.SMOKE_SEED, d['pilot']['rate'], 2, d['max_response']); n = dict(replies=0, wrong_score=0, hi=0, lo=0, paid=0)
        for f in sorted((self.dir / 'smoke/rollouts').glob('*.jsonl')):
            for r in map(json.loads, f.read_text().splitlines()):
                g = json.loads(r['gts']) if isinstance(r['gts'], str) else r['gts']; x = tasks.parse(r['output'])[0]; hi, lo = tasks.accepts(x, g['x_hi']), tasks.accepts(x, g['x_lo'])
                n['replies'] += 1; n['hi'] += hi; n['lo'] += lo and not hi; n['paid'] += r['score'] == 1.; n['wrong_score'] += r['score'] != float(hi or lo)
        m = [json.loads(x)['data'] for x in (self.dir / 'smoke/metrics.jsonl').read_text().splitlines()]; n.update(steps=len(m), rollout_probs_diff_mean=[x['training/rollout_probs_diff_mean'] for x in m], grad_norm_positive=all(x['actor/grad_norm'] > 0 for x in m))
        ok = n['replies'] == 512 and n['wrong_score'] == 0 and n['lo'] > 0 and n['hi'] > 0 and n['paid'] == n['hi'] + n['lo'] and len(m) == 2 and n['grad_norm_positive'] and max(n['rollout_probs_diff_mean']) < .05
        self.write('smoke.json', dict(n, ok=ok))
        if not ok: raise RuntimeError(f'smoke: {n}')

    def smoke_twice(self):
        """a fault of one bad hour must not move all runs of a model behind the other experiments; a wrong reward fails both times"""
        for attempt in (1, 2):
            try: return self.smoke()
            except OutOfTime: raise
            except (RuntimeError, subprocess.CalledProcessError, OSError) as e:
                self.note(f'smoke test failed (attempt {attempt}):', str(e)[:300])
                if attempt == 2: raise
                if (self.dir / 'smoke').exists(): (self.dir / 'smoke').rename(self.dir / f'smoke.failed-{time.strftime("%m%d_%H%M%S")}')

    def one(self, arm, seed):
        d = self.decisions(); run = f'{arm}-{seed}'; self.train(run, arm, seed, d['pilot']['rate'], d['steps'], d['max_response']); self.wandb(run)
        (self.dir / run / 'a3_code.json').write_text(json.dumps(guard.code_digests(), indent=1))          # run_config.json lists the files of the suite only
        self.sample(run + '-eval', 'test', N_ANSWERS, 2000 + seed, {f'eval/{run}/step_{k}': self.dir / run / f'adapters/step_{k}' for k in self.steps(d)}, d['max_response'])
        for k in self.steps(d)[:-1]: shutil.rmtree(self.dir / run / f'adapters/step_{k}', ignore_errors=True)          # answers are stored; the disk is needed for A1-b (their digests stay in DONE)

    def predict(self):
        from . import predict3
        if (self.dir / 'registration3.json').exists():
            if sha(self.dir / 'predictions3.json') != self.read('registration3.json')['predictions_sha256']: raise SystemExit('refused: predictions differ from the frozen ones')
            if not (self.dir / 'registration3_stamp.json').exists(): self.note('time stamp of the frozen predictions:', self.stamp())
            return
        self.decisions(); self.write('predictions3.json', predict3.predictions(self.suite))
        self.write('registration3.json', dict(version=S.VERSION, model=self.model, predictions_sha256=sha(self.dir / 'predictions3.json'), suite_predictions_sha256=sha(self.suite / 'predictions.json'), code=guard.code_digests(), written=time.strftime('%F %T %z')))
        self.note('predictions of the arm both frozen:', sha(self.dir / 'predictions3.json')[:16], 'time stamp:', self.stamp())

    def stamp(self):
        q, r, f = (self.dir / f'registration3.{x}' for x in ('tsq', 'tsr', 'json')); subprocess.run(['openssl', 'ts', '-query', '-data', str(f), '-sha256', '-cert', '-out', str(q)], check=True, stderr=subprocess.DEVNULL)
        for url in chain.STAMPS:
            c = subprocess.run(['curl', '-s', '-f', '-m', '60', '-H', 'Content-Type: application/timestamp-query', '--data-binary', f'@{q}', '-o', str(r), url])
            if c.returncode == 0 and (t := chain.stamp_info(r)) and t['sha256'] == sha(f): self.write('registration3_stamp.json', dict(t, authority=url)); return dict(t, authority=url)
        return None

    def ensure_stamp(self, minutes=120):
        """as in A2: a time stamp before the first run; when neither authority answers for two hours the runs start all the same, and the missing stamp is recorded"""
        for _ in range(minutes // 10):
            if (self.dir / 'registration3_stamp.json').exists() or self.stamp(): return
            self.note('no time stamp yet, next attempt in 10 minutes'); time.sleep(600)
        self.write('registration3_stamp.json', dict(authority=None, time=None, note='neither authority answered; only the SHA-256 in chain.log shows when the predictions were frozen')); self.note('RUNS START WITHOUT A TIME STAMP')

    def runs(self):
        reg = self.read('registration3.json')          # no run without frozen predictions
        if sha(self.dir / 'predictions3.json') != reg['predictions_sha256']: raise SystemExit('refused: predictions differ from the frozen ones')
        self.ensure_stamp(); self.step('smoke', self.smoke_twice); left = list(S.RUNS)
        for attempt in (1, 2):
            for arm, seed in list(left):
                if (self.dir / f'DONE_{arm}-{seed}').exists(): left.remove((arm, seed)); continue
                L = self.lengths()
                if L and max(L) > self.left() and not (self.dir / f'{arm}-{seed}' / 'DONE').exists(): raise OutOfTime(f'budget or deadline: the next run takes about {max(L):.1f} hours, {self.left():.1f} are left')
                try: self.step(f'{arm}-{seed}', self.one, arm, seed); left.remove((arm, seed))
                except OutOfTime: raise
                except (RuntimeError, subprocess.CalledProcessError, OSError) as e: self.note(f'{arm}-{seed} interrupted (attempt {attempt}):', str(e)[:200])
            if not left: break
        if left: raise RuntimeError('unfinished runs: ' + ', '.join(f'{a}-{s}' for a, s in left))
        (self.dir / 'DONE_runs').write_text(time.strftime('%F %T\n'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['predict', 'runs', 'analysis']); ap.add_argument('--model', choices=list(S.MODELS)); ap.add_argument('--path'); ap.add_argument('--exp', required=True); ap.add_argument('--suite', required=True); ap.add_argument('--gpus', type=int, default=2); a = ap.parse_args()
    guard.signed(a.exp)
    if a.stage == 'analysis':
        from . import analyze3
        analyze3.main(['--exp', a.exp, '--suite', a.suite]); return
    c = Both(a.model, a.path, a.exp, a.suite, a.gpus)
    def told(*_): raise Told('told to stop (time limit)')
    signal.signal(signal.SIGTERM, told)
    try: c.verify(); getattr(c, a.stage)()
    except (RuntimeError, SystemExit, subprocess.CalledProcessError, OSError, KeyError, ValueError) as e:
        if isinstance(e, OutOfTime): (c.dir / 'TIME_STOP').write_text(f'{e}\n')
        c.note('STOPPED:', type(e).__name__, str(e)[:500]); sys.exit(1)
    c.note(a.stage, 'finished')


if __name__ == '__main__': main()
