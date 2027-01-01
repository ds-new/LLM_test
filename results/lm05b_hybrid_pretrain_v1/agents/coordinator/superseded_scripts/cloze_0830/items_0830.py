#!/usr/bin/env python3
"""Per-item results of lm-eval runs (run_cloze_0830.sh outputs), read-only.

    python3 items_0830.py extract RUN_DIR            # prints one JSON line: {task: [metric, n, "0101..."]} by doc_id order
    python3 items_0830.py compare RUN_DIR_A RUN_DIR_B # batch-invariance check: max |loglik difference| per task, and
                                                      # how many items change their correctness
RUN_DIR is the --output_path of one run (/root/autodl-tmp/eval/cloze_0830/NAME). The registered metrics: acc for
lambada_openai, piqa, winogrande, arc_easy, social_iqa, boolq; acc_norm for hellaswag, arc_challenge and openbookqa.
A task is refused if a doc_id repeats or a per-item metric is missing.
"""
import glob
import json
import os
import sys

METRIC = {'lambada_openai': 'acc', 'piqa': 'acc', 'hellaswag': 'acc_norm', 'winogrande': 'acc', 'arc_easy': 'acc',
          'arc_challenge': 'acc_norm', 'social_iqa': 'acc', 'boolq': 'acc', 'openbookqa': 'acc_norm'}


def samples(run_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, '**', 'samples_*.jsonl'), recursive=True)):
        task = os.path.basename(p)[len('samples_'):].rsplit('_', 1)[0]
        rows = {}
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if r['doc_id'] in rows:
                    raise SystemExit('refused: doc_id %s repeats in %s' % (r['doc_id'], p))
                rows[r['doc_id']] = r
        if task in out:
            raise SystemExit('refused: two samples files for %s' % task)
        out[task] = rows
    return out


def lls(r):
    v = []
    for x in r.get('resps', []):
        y = x[0] if isinstance(x, list) else x
        v.append(float(y[0]) if isinstance(y, (list, tuple)) else float(y))
    return v


def main():
    mode = sys.argv[1]
    if mode == 'extract':
        S = samples(sys.argv[2])
        res = {}
        for task, rows in S.items():
            m = METRIC.get(task)
            if m is None:
                continue
            ids = sorted(rows)
            if any(m not in rows[i] for i in ids):
                raise SystemExit('refused: %s lacks per-item %s' % (task, m))
            res[task] = [m, len(ids), ''.join('1' if float(rows[i][m]) > 0.5 else '0' for i in ids)]
        print(json.dumps(res, separators=(',', ':')))
    elif mode == 'compare':
        A, B = samples(sys.argv[2]), samples(sys.argv[3])
        for task in sorted(set(A) & set(B)):
            a, b = A[task], B[task]
            common = sorted(set(a) & set(b))
            dmax, flips = 0.0, 0
            for i in common:
                la, lb = lls(a[i]), lls(b[i])
                if len(la) == len(lb) and la:
                    dmax = max(dmax, max(abs(x - y) for x, y in zip(la, lb)))
                m = METRIC.get(task, 'acc')
                if m in a[i] and m in b[i] and (float(a[i][m]) > 0.5) != (float(b[i][m]) > 0.5):
                    flips += 1
            print('%s: %d common items, max |loglik diff| %.3e, %d correctness flips' % (task, len(common), dmax, flips))
    else:
        raise SystemExit('usage: items_0830.py extract RUN | compare RUN_A RUN_B')


if __name__ == '__main__':
    main()
