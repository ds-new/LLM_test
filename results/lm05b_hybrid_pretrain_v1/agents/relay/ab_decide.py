"""Anneal mix A/B decision, pre-registered 12-28 14:15 (agents/anneal_ab_design_1415.md) before any stage-1-end result.

Inputs, per arm X in ARMS: the arm's final eval in /root/autodl-tmp/runs/a800x2_ab_X/metrics.jsonl (val/<domain>/bpb at the
arm's last step) and, if present, relay/ab_X_dedup.json {"en_dedup_bpb": ...} (English val documents without an exact copy
in any stage-1 or anneal source, scored alone). Rule:
  E  = English dedup-subset BPB if every arm has it, else val/en_web/bpb for every arm (same metric for all arms)
  M5 = mean of the five val BPBs
  1. an arm is a candidate if M5 <= min(M5) + 0.003 and no domain BPB is worse than arm A's by more than 0.010
  2. among candidates the lowest E wins; arms within 0.002 of the lowest E are tied, and a tie goes to the first of
     TIE_ORDER (B: less repeated English, then A: the configured mix, then C: the stage-1 mix continued)
  3. if no arm is a candidate, or arm A has no result, the configured mix A is used and the outcome is flagged
Writes relay/ab_decision.json and prints it. Pure function of the inputs: the same files give the same choice.
"""
import json
import os
import sys

RUNS = os.environ.get('LM05B_RUNS', '/root/autodl-tmp/runs')
HERE = os.path.dirname(os.path.abspath(__file__))
DOMS = ('en_web', 'zh_web', 'code', 'math', 'wiki')
TIE_ORDER = ('B', 'A', 'C')
M5_MARGIN, DOMAIN_GUARD, E_TIE = 0.003, 0.010, 0.002


def final_eval(arm):
    path = os.path.join(RUNS, 'a800x2_ab_' + arm, 'metrics.jsonl')
    if not os.path.exists(path):
        return None
    best = None
    for line in open(path):
        r = json.loads(line)
        if all('val/%s/bpb' % d in r for d in DOMS) and (best is None or r['step'] >= best['step']):
            best = r
    return None if best is None else {'step': best['step'], **{d: best['val/%s/bpb' % d] for d in DOMS}}


def decide(arms):
    res = {a: final_eval(a) for a in arms}
    out = {'arms': arms, 'evals': res, 'rule': {'M5_margin': M5_MARGIN, 'domain_guard_vs_A': DOMAIN_GUARD,
                                                'E_tie': E_TIE, 'tie_order': TIE_ORDER}}
    have = [a for a in arms if res[a] is not None]
    if 'A' not in have:
        out.update(choice='A', flag='arm A has no final eval: configured mix used'); return out
    ded = {}
    for a in have:
        p = os.path.join(HERE, 'ab_%s_dedup.json' % a)
        if os.path.exists(p):
            ded[a] = json.load(open(p)).get('en_dedup_bpb')
    use_dedup = all(ded.get(a) is not None for a in have)
    E = {a: (ded[a] if use_dedup else res[a]['en_web']) for a in have}
    M5 = {a: sum(res[a][d] for d in DOMS) / len(DOMS) for a in have}
    cand = [a for a in have if M5[a] <= min(M5.values()) + M5_MARGIN
            and all(res[a][d] <= res['A'][d] + DOMAIN_GUARD for d in DOMS)]
    out.update(E_metric='en_dedup_bpb' if use_dedup else 'val/en_web/bpb (dedup score missing for some arm)',
               E=E, M5=M5, candidates=cand)
    if not cand:
        out.update(choice='A', flag='no candidate: configured mix used'); return out
    best = min(E[a] for a in cand)
    tied = [a for a in cand if E[a] <= best + E_TIE]
    choice = sorted(tied, key=lambda a: TIE_ORDER.index(a) if a in TIE_ORDER else len(TIE_ORDER))[0]
    out.update(tied=tied, choice=choice, flag='')
    return out


if __name__ == '__main__':
    arms = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A', 'B', 'C']
    d = decide(arms)
    tmp = os.path.join(HERE, 'ab_decision.json.tmp')
    json.dump(d, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(HERE, 'ab_decision.json'))
    print(json.dumps(d, indent=1))
