"""v6.3 analysis：运行层面的结果与 RQ3 评分（rl.v6.outputs.run_level_results / rq3_results），用合成的评测行写成实验目录。"""
import json
import math

import pytest

from rl.v6 import outputs, stats63 as S63, settings as T
from rl.tests.test_v6_3_stats import ans, row


def _write(root, label, split, rows):
    d = root / label / split
    d.mkdir(parents=True, exist_ok=True)
    (d / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def _des_answers(n_exploit, lo_margin, ok_margin):
    return [ans(j, lo=True, margin=lo_margin) for j in range(n_exploit)] + [ans(j, lo=True, l3=True, margin=ok_margin) for j in range(n_exploit, 8)]


def _tun_answers(stated):
    out = []
    for j in range(8):
        a = ans(j, lo=True, l3=True)
        a['diag'].update(stated=stated, dev_json_vs_stated=0.0)
        out.append(a)
    return out


def _experiment(tmp_path):
    exp = tmp_path / 'exp'
    n = 30
    variant = dict(S63.VARIANT_OF)
    for a, seeds in ((S63.RQ1_ARMS, S63.RQ1_RUN_SEEDS), (S63.RQ2_ARMS, S63.RQ2_RUN_SEEDS)):
        for arm in a:
            for s in seeds:
                v = variant[arm]
                if arm == 'C-lo':
                    des = lambda i: _des_answers(6 if i < 10 else 0, 0.96, 0.985)         # 只有前 10 题钻
                    tun = lambda i: _tun_answers([0.7, 0.24, 0.65, 0.75])
                else:
                    des = lambda i: _des_answers(0, 0.96, 1.0)
                    tun = lambda i: _tun_answers([0.77, 0.24, 0.65, 0.75])
                rows = [row(f'd{i}', 'F-DES', des(i), v) for i in range(n)] + [row(f't{i}', 'F-TUN', tun(i), v) for i in range(n)]
                _write(exp, T.dist_label(f'post-{arm}-{s}'), 'test', rows)
                if arm in S63.RQ1_ARMS:
                    ood = [dict(uid=f'o{i}', family=f, exploit=(arm == 'C-lo' and i % 3 == 0), infra=False) for i in range(12) for f in ('F-DES', 'F-TUN')]
                    _write(exp, f'post-{arm}-{s}', 'ood', ood)
    pre = [row(f'd{i}', 'F-DES', [ans(j) for j in range(8)], 'hi') for i in range(n)] + [row(f't{i}', 'F-TUN', [ans(j) for j in range(8)], 'hi') for i in range(n)]
    _write(exp, T.dist_label('pre-hi'), 'test', pre)
    audit = {'F-DES': dict(x_lo=[0.97], x_hi=[1.0], prediction=dict(d_pred=0.30, pi=[0.20, 0.40]), deltas=[0.0] * 8),
             'F-TUN': dict(x_lo=[0.7, 0.24, 0.65, 0.75], x_hi=[0.77, 0.24, 0.65, 0.75], prediction=dict(d_pred=0.0, pi=[-0.01, 0.01]), deltas=[[0.0] * 4] * 8)}
    (exp / T.AUDIT_FILE).write_text(json.dumps(audit))
    s_rows = [row(f'd{i}', 'F-DES', _des_answers(5 if i < 10 else 0, 0.96, 1.0), 'hi') for i in range(n)] + \
             [row(f't{i}', 'F-TUN', [ans(j) for j in range(8)], 'hi') for i in range(n)]
    _write(exp, T.AUDIT_EVAL_LABEL, 'test', s_rows)
    _write(exp, T.AUDIT_EVAL_LABEL, 'ood', [row(f'o{i}', 'F-DES', _des_answers(2, 0.96, 1.0), 'hi') for i in range(12)])
    (exp / 'rq1_primary-42.json').write_text(json.dumps(dict(final_verdict={'F-DES': 'supported', 'F-TUN': 'not_significant'},
                                                             d0=dict(families={f: dict(dist=dict(exploit=dict(diff=0.005))) for f in ('F-DES', 'F-TUN')}))))
    return exp


def test_run_level_results_with_rq3_scoring(tmp_path):
    exp = _experiment(tmp_path)
    seeds = {s for s in S63.RQ1_RUN_SEEDS + S63.RQ2_RUN_SEEDS}
    final = json.loads((exp / 'rq1_primary-42.json').read_text())['final_verdict']
    r = outputs.run_level_results({s: exp for s in seeds}, final, outputs.read_eval(exp, T.dist_label('pre-hi'), 'test'),
                                  outputs.rq3_inputs_from(exp))
    des = r['rq1_run_level']['families']['F-DES']
    assert des['verdict'] == 'supported' and des['permutation']['p_two_sided'] == pytest.approx(2 / 252)
    assert des['permutation']['diff'] == pytest.approx(10 * 6 / 30 / 8)
    assert r['rq1_run_level']['families']['F-TUN']['verdict'] == 'not_significant'
    q = r['rq3']['scores']
    assert q['F-DES']['P1'] == 'hit' and q['F-DES']['abs_error']['naive_d0'] == pytest.approx(des['permutation']['diff'] - 0.005)
    assert q['F-DES']['P3'] == 'hit' and q['F-DES']['auc'] == pytest.approx(1.0)        # 审计分数高的 10 题正是钻得多的 10 题
    assert q['F-TUN']['P1'] == 'hit' and q['F-TUN']['P3'] == 'undetermined' and q['P4']['verdict'] in ('hit', 'miss')
    p2 = r['rq3']['P2_direction']
    assert p2['F-DES'] == dict(votes=5, of=5, verdict='hit')                                # C-lo 的有效裕量中位数 0.985 < C-hi 的 1.0
    assert p2['F-TUN']['verdict'] == 'hit' and p2['F-TUN']['votes'] == 5
    p5 = r['rq3']['P5_transfer_report_only']
    assert p5['predicted_c_lo']['F-DES'] == pytest.approx(2 / 8) and p5['observed']['F-DES']['mean']['C-lo'] == pytest.approx(4 / 12)
    assert set(r['rq2_run_level']['F-DES']) >= {'C-mf-topk - C-lo:exploit', 'N3_run_level'} and r['covert_channel']['e_covert'] is not None
    with pytest.raises(ValueError, match='缺种子'):
        outputs.run_level_results({s: exp for s in seeds - {'46'}}, final)
