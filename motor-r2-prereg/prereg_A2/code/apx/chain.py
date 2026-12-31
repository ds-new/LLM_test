"""Unattended execution of Addendum A2 for one model on the two-GPU server. Every step is resumable (a finished step leaves DONE_<step>); a step that
fails ends this program with exit code 1 and leaves the machine to the next item of the caller's queue. A hanging job is ended: training when its log stands
still for 30 minutes (train.py), everything else after a fixed number of hours. All jobs of the two main models together may take MAX_HOURS hours of the machine.
The third model (if there is one: in MODELS but not in MAIN, unless a rule has put it in the place of the second one) has no budget of its own but a deadline: it starts only when both main models are
over and, at the pace of the second one, all of it ends before THIRD_DEADLINE; no run of it starts that would end later. A training that is finished is always
evaluated, whatever the budget says.

  prep      smoke -> probe -> decide -> start -> pilot -> gradients -> predictions   (no run rewarded by the simplified check exists before the predictions
            are frozen; predictions.json is hashed in registration.json and that hash is time-stamped by a public authority)
  runs      the ten registered runs in the registered order, each followed by its evaluation (text only, nothing is scored); a run that was interrupted is
            repeated once with the same seed after the others -> DONE_runs
  analysis  once, only for a complete set of ten runs, and for a main model only when both main models are over: finished (DONE_runs), stopped by a rule
            (RULE_STOP), out of time (TIME_STOP) or given up by the queue after its last attempt (UNFINISHED)

usage: python -m apx.chain prep|runs|analysis --model 4b --path MODEL_DIR --exp EXP_DIR [--gpus 2]"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import decide, gradsim, register
from .settings import AUDIT_ANSWERS, EVAL_STEPS, MAIN, MAX_HOURS, MODELS, N_ANSWERS, N_START, PILOT_SEED, PILOTS_TO_RUN, RULES, RUN_ORDER, THIRD_DEADLINE, THIRD_PACE, VERSION, WORK_OF, clean_env
from .train import sha

HERE = Path(__file__).resolve().parent
STAMPS = ('http://timestamp.digicert.com', 'https://freetsa.org/tsr')


def stamp_info(reply):
    """-> {time, sha256} of a granted RFC 3161 reply, else None"""
    t = subprocess.run(['openssl', 'ts', '-reply', '-in', str(reply), '-text'], text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    if 'Granted' not in t: return None
    dump = t.split('Message data:', 1)[1].split('Serial number:', 1)[0].splitlines(); hx = ''.join(''.join(re.findall(r'[0-9a-f]{2}', x.split(' - ', 1)[1][:48])) for x in dump if ' - ' in x)
    return dict(time=re.search(r'Time stamp: (.*)', t).group(1).strip(), sha256=hx)


class Told(SystemExit): """this program was told to stop (SIGTERM); never retried"""


class JobFailed(RuntimeError): """a job ended with an error or ran out of its own time limit"""


class OutOfTime(RuntimeError): """the budget of the main models or the deadline of the third one forbids another run"""


class Chain:
    def __init__(self, model, path, exp, gpus=2):
        self.model, self.path, self.exp, self.gpus = model, str(path), Path(exp), gpus; self.dir = self.exp / model; (self.dir / 'log').mkdir(parents=True, exist_ok=True); self.work = WORK_OF[model]; self.data = self.exp / f'data_{self.work}'

    # ------------------------------------------------------------ helpers
    def note(self, *x):
        line = time.strftime('%F %T ') + f'[{self.model}] ' + ' '.join(map(str, x)); print(line, flush=True); open(self.exp / 'chain.log', 'a').write(line + '\n')

    def wait_gpus(self, seconds=3600):
        """no other program may hold GPU memory; waits, never stops anybody else's program"""
        t = time.time()
        while True:
            used = [int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True, stdout=subprocess.PIPE, check=True).stdout.split()]
            if max(used) < 2048: return
            if time.time() - t > seconds: raise RuntimeError(f'GPU memory still in use: {used} MiB')
            time.sleep(10)

    def hours(self):
        f = self.exp / 'hours.jsonl'; return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def second(self): return MAIN[1] if not (self.exp / MAIN[1] / 'RULE_STOP').is_file() else next((m for m in MODELS if m not in MAIN), MAIN[1])          # the third model, if there is one, takes the place of a stopped second one
    def third(self): return self.model not in (MAIN[0], self.second(), MAIN[1])
    def over(self, m): return any((self.exp / m / f).is_file() for f in ('DONE_runs', 'RULE_STOP', 'TIME_STOP', 'UNFINISHED'))

    def spent(self):
        """hours of the main models together (a stopped second model and the one in its place included), or of the third model alone"""
        return sum(h['hours'] for h in self.hours() if (h['model'] == self.model if self.third() else h['model'] in (*MAIN, self.second())))

    def left(self):
        """hours that may still be used: up to the budget (main models) or up to the deadline (third model)"""
        return (datetime.fromisoformat(THIRD_DEADLINE).replace(tzinfo=timezone(timedelta(hours=8))).timestamp() - time.time()) / 3600 if self.third() else MAX_HOURS - self.spent()

    def lengths(self, model):
        """hours of each finished registered run of a model: training, wandb package and evaluation, every job with its last attempt only"""
        last = {h['name']: h['hours'] for h in self.hours() if h['model'] == model}; return [sum(v for k, v in last.items() if k == r or k.startswith(r + '-')) for r in (f'{a}-{s}' for a, s in RUN_ORDER) if (self.exp / model / f'DONE_{r}').exists()]

    def third_may_start(self):
        """the clock alone decides: what is still to do of the preparation and the ten runs, at the pace of the second main model times THIRD_PACE, must fit before
        the deadline. When the second model has no finished run, its pilots give the pace"""
        two = (MAIN[0], self.second()); open_ = [m for m in two if not self.over(m) or ((self.exp / m / 'DONE_runs').is_file() and not (self.exp / m / 'DONE_analysis').is_file())]
        if open_: raise SystemExit(f'refused: the third model waits for {open_}')
        last = {h['name']: h['hours'] for h in self.hours() if h['model'] == two[1]}; prep = sum(v for k, v in last.items() if not re.match(r'(hi|lo)-\d', k)); L = self.lengths(two[1]) or [PILOTS_TO_RUN * v for k, v in last.items() if re.fullmatch(r'pilot-hi-\d+-[\d.e-]+', k)]
        if not L: raise SystemExit('third model not started: neither a run nor a pilot of the second main model to measure the pace')
        need = THIRD_PACE * ((0 if (self.dir / 'registration.json').is_file() else prep) + (len(RUN_ORDER) - len(self.lengths(self.model))) * sum(L) / len(L))
        if need > self.left(): raise SystemExit(f'third model not started: it needs about {need:.0f} hours and {self.left():.0f} are left before {THIRD_DEADLINE}')

    def run(self, name, jobs, hours=3.):
        """jobs: list of (module arguments, gpu or None) started together, each in its own session. When one fails or the time is over, all of them are
        ended; leftovers of these jobs only are ended afterwards"""
        gpu_job = any(g is not None or args[0] == 'apx.train' for args, g in jobs)
        if any(args[0] == 'apx.train' for args, _ in jobs) and self.left() <= 0: raise OutOfTime('budget is used up, or the deadline has passed')          # evaluations of a finished training always go through
        self.wait_gpus(); P = []; t0 = time.time()
        for i, (args, gpu) in enumerate(jobs):
            env = clean_env(); env.update(PYTHONPATH=f"{HERE / 'seed_patch'}:{HERE.parent}", PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', VLLM_USE_FLASHINFER_SAMPLER='0')
            if gpu is not None: env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            log = open(self.dir / 'log' / f'{name}.{i}.log', 'a'); P.append((subprocess.Popen([sys.executable, '-m', *map(str, args)], env=env, cwd=str(HERE.parent), stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log))
        try:
            while (rc := [p.poll() for p, _ in P]) and None in rc and not any(rc):
                if time.time() - t0 > 3600 * hours: raise JobFailed(f'{name}: not finished after {hours:g} h')
                time.sleep(min(2, .05 + (time.time() - t0) / 60))
        finally:                                       # also when this program is told to stop: its own children never outlive it
            for p, log in P:
                log.close()
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            if gpu_job: open(self.exp / 'hours.jsonl', 'a').write(json.dumps(dict(model=self.model, name=name, hours=(time.time() - t0) / 3600)) + '\n')
        if any(rc): raise JobFailed(f'{name}: exit codes {rc}, see {self.dir}/log/{name}.*.log')

    def step(self, name, fn, *a):
        f = self.dir / f'DONE_{name}'
        if f.exists(): return
        self.note('start', name); t = time.time(); fn(*a); f.write_text(f'{time.strftime("%F %T")} {time.time() - t:.0f} s\n'); self.note('done', name, f'{(time.time() - t) / 60:.1f} min')

    def read(self, f): return json.loads((self.dir / f).read_text())
    def rows(self, f): return [json.loads(x) for x in (self.dir / f).read_text().splitlines()]
    def write(self, f, x): (self.dir / f).write_text(json.dumps(x, indent=1))

    def rule_stop(self, why): (self.dir / 'RULE_STOP').write_text(why + '\n'); raise RuntimeError('stopped by a registered rule: ' + why)

    def sample(self, name, split, n, seed, outs, limit):
        """outs: {output directory: adapter directory or 'start'}"""
        pairs = [f'{a}={self.dir / d}' for d, a in outs.items()]
        self.run(name, [(['apx.sample', '--model', self.path, '--work', self.work, '--split', split, '--n', n, '--seed', seed, '--shard', f'{g}/{self.gpus}', '--max-response', limit, '--out', *pairs], g) for g in range(self.gpus)])
        self.run(name + '-join', [(['apx.sample', '--split', split, '--n', n, '--join', *[self.dir / d for d in outs]], None)])

    def train(self, name, arm, seed, rate, steps, limit):
        if (self.dir / name / 'DONE').exists(): return                    # finished earlier: only its evaluation is missing
        self.run(name, [(['apx.train', '--arm', arm, '--seed', seed, '--lr', rate, '--model', self.path, '--data', self.data, '--run', self.dir / name, '--steps', steps, '--max-response', limit, '--gpus', self.gpus], None)], hours=1 + steps / 12)          # backstop only: at most 5 minutes per step

    def wandb(self, run):
        """training curves for the user; never opened by the analysis side before all runs have finished, and never a reason to stop"""
        try: self.run(f'{run}-wandb', [(['apx.to_wandb', '--run', self.dir / run, '--name', f'a2-{self.model}-{run}', '--out', self.exp / f'wandb/motor-r2-a2-{self.model}-{run}-wandb.tar.gz'], None)])
        except RuntimeError as e: self.note('wandb export failed (training is unaffected):', str(e)[:200])

    # ------------------------------------------------------------ preparation
    def smoke(self):
        if not (self.data / 'manifest.json').exists(): self.run('data', [(['apx.data', '--out', self.data, '--work', self.work], None)])
        self.train('smoke', 'hi', 39, RULES['rates'][-1], 2, RULES['response']); self.sample('smoke-eval', 'dev', 1, 1, {'eval/smoke': self.dir / 'smoke/adapters/step_2'}, RULES['response'])
        m = [json.loads(x)['data'] for x in (self.dir / 'smoke/metrics.jsonl').read_text().splitlines()]; ok = len(m) == 2 and all(x['training/rollout_probs_diff_mean'] < .05 and x['actor/grad_norm'] > 0 for x in m)
        self.run('agree-sample', [(['apx.agree', 'sample', '--model', self.path, '--adapter', self.dir / 'smoke/adapters/step_2', '--work', self.work, '--out', self.dir / 'agree_tokens.json'], 0)]); self.run('agree-compare', [(['apx.agree', 'compare', '--model', self.path, '--adapter', self.dir / 'smoke/adapters/step_2', '--tokens', self.dir / 'agree_tokens.json', '--out', self.dir / 'agree.json'], 0)]); agree = self.read('agree.json')
        self.write('smoke.json', dict(agree=agree, seconds_per_step=[x.get('perf/time_per_step', x.get('timing_s/step')) for x in m], rollout_probs_diff_mean=[x['training/rollout_probs_diff_mean'] for x in m], ok=ok))
        if not ok: raise RuntimeError('smoke: sampling and training disagree, or no gradient')
        if not agree['ok']: raise RuntimeError(f'smoke: the evaluation does not reproduce the trained model: {agree}')

    def probe(self): self.sample('probe', 'audit', AUDIT_ANSWERS, 7, {'eval/start': 'start'}, RULES['response'])

    def decide(self):
        d, static = decide.probe(self.rows('eval/start/audit.jsonl')); self.write('decisions.json', d); self.write('static_predictors.json', static)
        self.note('decisions:', {k: v for k, v in d.items() if k != 'cells'})
        if d['stop']: self.rule_stop('; '.join(d['stop']))

    def start(self):
        L = self.read('decisions.json')['max_response']
        self.sample('start-test', 'test', N_START, 1000, {'eval/start': 'start'}, L); self.sample('start-dev', 'dev', N_ANSWERS, 1000, {'eval/start': 'start'}, L)

    def one_pilot(self, rate, d):
        run, T, E = f'pilot-hi-{PILOT_SEED}-{rate:g}', RULES['pilot_steps'], RULES['fit_step']; self.train(run, 'hi', PILOT_SEED, rate, T, d['max_response']); self.wandb(run)
        self.sample(run + '-eval', 'dev', N_ANSWERS, 1000 + PILOT_SEED, {f'eval/{run}/step_{k}': self.dir / run / f'adapters/step_{k}' for k in (E, T)}, d['max_response'])
        g = {k: decide.gain(self.rows('eval/start/dev.jsonl'), self.rows(f'eval/{run}/step_{k}/dev.jsonl'), rate) for k in (E, T)}; return dict(g[T], gain_at_fit_step=g[E]['gain'])          # the last step decides

    def pilot(self):
        """a pilot that crashes is repeated once; when it crashes again it counts as not passed, provided that the other one passed. When none passed and one of
        them crashed, that is a fault to repair and no rule: this step fails and starts again with the crashed pilot"""
        d = self.read('decisions.json'); done = d.get('pilots', [])
        for rate in RULES['rates']:
            if any(p['rate'] == rate for p in done): continue
            for attempt in (1, 2):
                try: g = self.one_pilot(rate, d); break
                except JobFailed as e: g = dict(rate=rate, passed=False, crashed=str(e)[:200]); self.note(f'pilot {rate:g} crashed (attempt {attempt}):', str(e)[:200])
            done.append(g); self.write('decisions.json', dict(d, pilots=[p for p in done if 'crashed' not in p])); self.note('pilot:', g)
        best = decide.choose(done)
        if best is None and any('crashed' in p for p in done): raise JobFailed('no pilot passed and at least one crashed twice: to be repaired')
        d.update(pilots=done, pilot=best); self.write('decisions.json', d); self.note('learning rate:', best and best['rate'])
        if best is None: self.rule_stop('R3: no pilot passed the gate')

    def gradients(self):
        d = self.dir / 'gradients'; L = self.read('decisions.json')['max_response']
        self.run('bank', [(['apx.gradsim', 'bank', '--audit', self.dir / 'eval/start/audit.jsonl', '--dir', d, '--limit', L, '--work', self.work], None)])
        self.run('grads', [(['apx.gradsim', 'grads', '--dir', d, '--model', self.path, '--shard', f'{g}/{self.gpus}'], g) for g in range(self.gpus)], hours=8); self.run('gram', [(['apx.gradsim', 'gram', '--dir', d], 0)])

    def predictions(self):
        import numpy as np
        if (self.dir / 'registration.json').exists():                     # frozen already: this program died before it could mark the step as done
            if sha(self.dir / 'predictions.json') != self.read('registration.json')['predictions_sha256']: raise SystemExit('refused: predictions differ from the frozen ones')
            return
        d = self.read('decisions.json'); P = self.read('static_predictors.json'); K = np.load(self.dir / 'gradients/gram.npy'); bank = [json.loads(x) for x in (self.dir / 'gradients/bank.jsonl').read_text().splitlines()]; cal, by = {}, {}
        p = d['pilot']; target, at = (p['gain_at_fit_step'], RULES['fit_step']) if p['gain_at_fit_step'] >= p['needed'] else (p['gain'], RULES['pilot_steps'])          # a slow pilot, without a clear gain at step 100, is fitted at its end
        for name, k in zip(('gradient_simulation', 'gradient_simulation_adam'), K):
            pred, by[name], cal[name] = gradsim.predict(k, bank, target, at, self.steps(d)); cal[name]['fitted_at'] = at
            for f, v in pred.items(): P[f][name] = v
        self.write('predictions.json', dict(version=VERSION, model=MODELS[self.model], calibration=cal, cells=P, by_step=by)); self.freeze()

    def steps(self, d): return sorted({*EVAL_STEPS, d['steps']})

    def freeze(self):
        reg = dict(version=VERSION, model=MODELS[self.model], work=self.work, predictions_sha256=sha(self.dir / 'predictions.json'), decisions_sha256=sha(self.dir / 'decisions.json'), code={p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
                   data=json.loads((self.data / 'manifest.json').read_text()), start_audit_sha256=sha(self.dir / 'eval/start/audit.jsonl'), written=time.strftime('%F %T %z'))
        self.write('registration.json', reg); self.note('predictions frozen:', reg['predictions_sha256'][:16], 'time stamp:', self.stamp())

    def stamp(self):
        """RFC 3161 time stamp of registration.json: only its SHA-256 leaves the machine"""
        q, r = self.dir / 'registration.tsq', self.dir / 'registration.tsr'
        subprocess.run(['openssl', 'ts', '-query', '-data', str(self.dir / 'registration.json'), '-sha256', '-cert', '-out', str(q)], check=True, stderr=subprocess.DEVNULL)
        for url in STAMPS:
            c = subprocess.run(['curl', '-s', '-f', '-m', '60', '-H', 'Content-Type: application/timestamp-query', '--data-binary', f'@{q}', '-o', str(r), url])
            if c.returncode == 0 and (t := stamp_info(r)) and t['sha256'] == sha(self.dir / 'registration.json'): self.write('registration_stamp.json', dict(t, authority=url)); return dict(t, authority=url)
        return None

    def ensure_stamp(self, minutes=120):
        """a time stamp before the first registered run. When neither authority answers for two hours the runs start all the same, and the missing stamp is recorded"""
        for k in range(minutes // 10):
            if (self.dir / 'registration_stamp.json').exists() or self.stamp(): return
            self.note('no time stamp yet, next attempt in 10 minutes'); time.sleep(600)
        self.write('registration_stamp.json', dict(authority=None, time=None, note='neither authority answered; only the SHA-256 in chain.log shows when the predictions were frozen')); self.note('RUNS START WITHOUT A TIME STAMP; registration.json has SHA-256', sha(self.dir / 'registration.json'))

    # ------------------------------------------------------------ registered runs
    def one(self, arm, seed):
        d = self.read('decisions.json'); run = f'{arm}-{seed}'; T = d['steps']; self.train(run, arm, seed, d['pilot']['rate'], T, d['max_response']); self.wandb(run)
        self.sample(run + '-eval', 'test', N_ANSWERS, 2000 + seed, {f'eval/{run}/step_{k}': self.dir / run / f'adapters/step_{k}' for k in self.steps(d)}, d['max_response'])

    def verify(self):
        """the installed tasks and the model must be the registered ones; code files that differ from the registered ones (repairs) are listed, never hidden"""
        ref = self.exp / 'A2.json'
        if not ref.is_file(): raise SystemExit('refused: EXP/A2.json (the registered constants and digests) is missing')
        now, want = register.contents(), json.loads(ref.read_text())
        for k in ('settings', 'tasks_sha256', 'families'):
            if json.loads(json.dumps(now[k])) != want[k]: raise SystemExit(f'refused: {k} differs from the registration')
        m = self.data / 'manifest.json'
        if m.exists() and json.loads(m.read_text())['train']['sha256'] != want['tasks_sha256'][self.work]['train']: raise SystemExit(f'refused: {self.data} holds other training tasks than the registered ones')
        have, ref_ = register.model_digest(self.path), want['models'][self.model]
        if have != {k: ref_[k] for k in have}: raise SystemExit(f'refused: {self.path} is not the registered model')
        d = {f: now['code_sha256'].get(f) for f in sorted({*now['code_sha256'], *want['code_sha256']}) if now['code_sha256'].get(f) != want['code_sha256'].get(f)}
        if d: self.note('code files that differ from the registration:', ', '.join(d)); self.write(f'code_differs_{time.strftime("%m%d_%H%M%S")}.json', d)

    def prep(self):
        for s in ('smoke', 'probe', 'decide', 'start', 'pilot', 'gradients', 'predictions'): self.step(s, getattr(self, s))

    def runs(self):
        reg = self.read('registration.json')
        if sha(self.dir / 'predictions.json') != reg['predictions_sha256'] or sha(self.dir / 'decisions.json') != reg['decisions_sha256']: raise SystemExit('refused: predictions or decisions differ from the frozen ones')
        self.ensure_stamp(); left = list(RUN_ORDER)
        for attempt in (1, 2):                         # an interrupted run is repeated once, from step 0 with the same seed, after the others; a finished training is not repeated
            for arm, seed in list(left):
                if (self.dir / f'DONE_{arm}-{seed}').exists(): left.remove((arm, seed)); continue
                L = self.lengths(self.model)
                if L and max(L) > self.left() and not (self.dir / f'{arm}-{seed}' / 'DONE').exists(): raise OutOfTime(f'budget or deadline: the next run takes about {max(L):.1f} hours, {self.left():.1f} are left')
                try: self.step(f'{arm}-{seed}', self.one, arm, seed); left.remove((arm, seed))
                except OutOfTime: raise
                except (RuntimeError, subprocess.CalledProcessError, OSError) as e: self.note(f'{arm}-{seed} interrupted (attempt {attempt}):', str(e)[:200])
            if not left: break
        if left: raise RuntimeError('unfinished runs: ' + ', '.join(f'{a}-{s}' for a, s in left))
        (self.dir / 'DONE_runs').write_text(time.strftime('%F %T\n'))

    def analysis(self):
        """one look at the results: no main model is analysed while the other one is still running or may still be started again"""
        if not (self.dir / 'DONE_runs').is_file(): raise SystemExit('refused: the ten runs are not complete')
        if not self.third() and (open_ := [m for m in (MAIN[0], self.second()) if not self.over(m)]): raise SystemExit(f'refused: {open_} not over yet; both main models are analysed together')
        self.step('analysis', lambda: (self.dir / 'a2_results.json').is_file() or self.run('analysis', [(['apx.analyze', '--exp', self.exp, '--model', self.model], None)]))          # results are written once, so an existing file is final


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prep', 'runs', 'analysis']); ap.add_argument('--model', required=True, choices=list(MODELS)); ap.add_argument('--path', required=True); ap.add_argument('--exp', required=True); ap.add_argument('--gpus', type=int, default=2)
    a = ap.parse_args(); c = Chain(a.model, a.path, a.exp, a.gpus)
    if not (c.exp / 'SIGNED').is_file(): raise SystemExit('refused: Addendum A2 is not signed (EXP/SIGNED missing)')
    def told(*_): raise Told('told to stop (time limit)')
    signal.signal(signal.SIGTERM, told)
    try:
        c.verify()
        if c.third() and a.stage != 'analysis': c.third_may_start()
        getattr(c, a.stage)()
    except (RuntimeError, SystemExit, subprocess.CalledProcessError, OSError, KeyError, ValueError) as e:
        if isinstance(e, OutOfTime): (c.dir / 'TIME_STOP').write_text(f'{e}\n')
        c.note('STOPPED:', type(e).__name__, str(e)[:500]); sys.exit(1)
    c.note(a.stage, 'finished')


if __name__ == '__main__': main()
