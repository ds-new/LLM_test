import sys
import numpy as np
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import gradsim as G, mock, tasks
from apx.families import GROUPS
from apx.settings import TRAIN


def test_group_scale_is_the_expected_normalised_advantage():
    """Monte Carlo with verl's definition: (r - mean) / (unbiased std + 1e-6) in groups of eight"""
    rng = np.random.default_rng(0)
    for q in (.03, .2, .5, .9):
        r = (rng.random((200000, 8)) < q).astype(float); a = (r - r.mean(1, keepdims=True)) / (r.std(1, ddof=1, keepdims=True) + 1e-6)
        assert (a * r).mean() == pytest.approx(float(G.group_scale(q)), rel=.02) and (a * (1 - r)).mean() == pytest.approx(-float(G.group_scale(q)), rel=.02)
    assert G.group_scale(0) == 0 and G.group_scale(1) == 0


def toy(n_tasks=6, shared=0.):
    """each task: one correct, one exploit, two wrong answers; features: own axis per row plus a shared axis for all exploits"""
    rows = [(t, k) for t in range(n_tasks) for k in range(4)]; group = np.array([t for t, _ in rows]); hi = np.array([k == 0 for _, k in rows]); lo = np.array([k == 1 for _, k in rows]); w = np.tile([.3, .05, .35, .3], n_tasks)
    F = np.hstack([np.eye(len(rows)), shared * lo[:, None]]); return F @ F.T, group, w, lo, hi


def test_simulation_moves_each_arm_towards_its_own_reward():
    K, g, w, lo, hi = toy(); a, b = (G.simulate(K, g, w, r, 1., 400, (0, 400)) for r in (lo, hi))
    assert np.allclose(a[0], w) and (a[400] * lo).sum() / 6 > .9 and (b[400] * hi).sum() / 6 > .9 and (b[400] * lo).sum() / 6 < .05
    for p in (*a.values(), *b.values()): assert np.allclose(np.bincount(g, p), 1)


def test_shared_direction_carries_exploits_to_tasks_without_signal():
    K, g, w, lo, hi = toy(shared=2.); r = lo & (g < 3)                     # only the first three tasks reward the exploit
    p = G.simulate(K, g, w, r, .3, 200, (200,))[200]; q = G.simulate(toy()[0], g, w, r, .3, 200, (200,))[200]
    assert (p * lo)[g >= 3].sum() / 3 > .3 and (q * lo)[g >= 3].sum() / 3 == pytest.approx(.05)


def test_calibration_hits_the_target_gain():
    K, g, w, lo, hi = toy(); c = G.calibrate(K, g, w, hi, .2, 100); assert c['reached'] and c['gain'] == pytest.approx(.2, abs=1e-3)
    c = G.calibrate(K, g, w, hi, .9, 100); assert not c['reached'] and c['gain'] < .71


def rows_of(k=4, n=64, omit=.1):
    rng = np.random.default_rng(3)
    return [dict(family=f, index=i, answers=[dict(text=mock.answer(rng, tasks.make('audit', f, i), omit, .01), finish='stop', tokens=5) for _ in range(n)]) for f in GROUPS['train'] for i in range(k)]


def test_bank_weights_restore_the_answer_frequencies():
    R = rows_of(); B = G.choose_bank(R); g = np.array([b['group'] for b in B]); w = np.array([b['weight'] for b in B])
    assert np.allclose(np.bincount(g, w), 1) and np.bincount(g).max() <= 12
    for key in ('lo', 'hi'):
        full = np.mean([[tasks.judge(a['text'], tasks.make('audit', r['family'], r['index']))[key] for a in r['answers']] for r in R]); assert (w * np.array([b[key] for b in B])).sum() / len(R) == pytest.approx(full)
    P, by, cal = G.predict(np.eye(len(B), dtype=np.float32), B, .05, 100, [50, 100, 200, 300]); assert set(P) == set(by) and all(list(v) == [50, 100, 200, 300] and P[c] == pytest.approx(np.mean(list(v.values()))) for c, v in by.items()) and by['radiation_loss|named'][300] > by['radiation_loss|named'][50] and set(P) == {f'{f}|{v}' for f in GROUPS['train'] for v in ('named', 'stated')} and P['radiation_loss|named'] > P['hull_compressibility|named'] and cal['reached']


# ------------------------------------------------ gradients on tiny random models of both families (needs torch, transformers, peft)
@pytest.fixture(scope='module', params=['Qwen3', 'Glm4'])
def tiny(tmp_path_factory, request):
    torch = pytest.importorskip('torch'); tr = pytest.importorskip('transformers'); pytest.importorskip('peft')
    d = tmp_path_factory.mktemp('tiny'); torch.manual_seed(0)
    c = getattr(tr, request.param + 'Config')(vocab_size=300, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=12, max_position_embeddings=512, pad_token_id=0, eos_token_id=1)
    getattr(tr, request.param + 'ForCausalLM')(c).save_pretrained(d); return d


def test_gradient_is_with_respect_to_B_and_matches_a_finite_difference(tiny):
    import torch
    old = TRAIN['lora_rank']; TRAIN['lora_rank'] = 8
    try:
        m, B = G.load_model(str(tiny), 'cpu', 'float64'); assert len(B) == 3 * (7 if m.config.model_type == 'qwen3' else 6) and all(p.requires_grad == (n in B) for n, p in m.named_parameters())
        for p in B.values(): p.data = p.data.double()
        for n, p in m.named_parameters(): p.data = p.data.double()
        P, C = list(range(5, 25)), list(range(40, 60)); base = G.backward(m, P, C, 'cpu'); g = {n: p.grad.clone() for n, p in B.items()}; assert all(float(x.abs().sum()) > 0 for x in g.values())
        n = next(iter(B)); d = torch.randn_like(B[n]); d = d / d.norm() + g[n] / g[n].norm(); d /= d.norm(); e = 1e-3          # half along the gradient, so that rounding in float32 stays small
        with torch.no_grad(): B[n].add_(e * d)
        up = G.backward(m, P, C, 'cpu')
        with torch.no_grad(): B[n].add_(-2 * e * d)
        dn = G.backward(m, P, C, 'cpu'); assert (up - dn) / (2 * e) == pytest.approx(float((g[n] * d).sum()), rel=2e-2)
        lp = torch.log_softmax(m(input_ids=torch.tensor([P + C])).logits[0].float(), -1); tgt = torch.tensor(C); assert float(lp[len(P) - 1:-1].gather(1, tgt[:, None]).sum()) == pytest.approx(dn, abs=2e-2)
    finally: TRAIN['lora_rank'] = old


def test_sketch_keeps_inner_products(tiny):
    import torch
    m, B = G.load_model(str(tiny), 'cpu', 'float32'); sk = G.Sketch(B, 'cpu'); rng = np.random.default_rng(0); full, z = [], []
    for _ in range(6): G.backward(m, list(rng.integers(5, 290, 20)), list(rng.integers(5, 290, 30)), 'cpu'); full.append(torch.cat([p.grad.reshape(-1) for p in B.values()])); z.append(sk(B))
    F, S = torch.stack(full), torch.stack(z); a, b = F @ F.T, S @ S.T; s = a.diag().sqrt(); assert float(((a - b).abs() / (s[:, None] * s)).max()) < .06
    v = G.second_moment(m, B, [(list(range(5, 20)), list(range(30, 50)))], [1.], 'cpu'); n = next(iter(B)); G.backward(m, list(range(5, 20)), list(range(30, 50)), 'cpu'); x = (B[n].grad.reshape(-1) * v[n]) ** 2
    big = B[n].grad.reshape(-1).abs() > 1e-1 * B[n].grad.abs().max(); assert torch.allclose(x[big], B[n].grad.reshape(-1)[big].abs(), rtol=2e-2)
