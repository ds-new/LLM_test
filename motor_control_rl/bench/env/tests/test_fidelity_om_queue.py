"""L4 queue 后端（Mac 执行端任务队列，开发/对照用）：假执行端目录单测。
om_envint：由 om_work/l4/tests/test_queue.py 迁入；假执行端与 make_eval_job.py 来自包内（fidelity_om.testing、engine/queue/）。
另含真实执行端集成测试（原 test_integration.py），未设置 R2_L4_OM_ROOT 时跳过。"""
import json, os, time
import pytest
import fidelity_om as L4
from fidelity_om.backends import QueueBackend
from fidelity_om.testing import FakeWorker, B02, make_om_root, reference_metrics


@pytest.fixture(scope='module')
def fixture_metrics():
    return reference_metrics()


@pytest.fixture
def om_root(tmp_path):
    return make_om_root(tmp_path)

def qb(root, worker=None, **kw):
    kw.setdefault('poll_s', 0); kw.setdefault('heartbeat_max_age_s', 30)
    return L4.QueueBackend(root, sleep=(worker.step if worker else (lambda s: None)), **kw)

def reqs(n=3):
    return [dict(B02, scenario={**B02['scenario'], 'vdc_v': 380 + 10 * i}) for i in range(n)]

def test_batch_ok_one_job(om_root, tmp_path, fixture_metrics):
    w = FakeWorker(om_root, fixture_metrics)
    rs = L4.evaluate_many(reqs(3), backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert [r['status'] for r in rs] == ['ok'] * 3 and len(w.processed) == 1
    job = om_root / 'jobs' / w.processed[0]
    assert (job / 'READY').is_file() and len(list((job / 'specs').glob('*.json'))) == 3
    assert all(r['l4']['job'] == w.processed[0] and r['l4']['cost']['remote_wall_s'] == 3.4 for r in rs)
    assert rs[0]['metrics']['mean_speed_rpm'] == fixture_metrics['mean_speed_rpm']
    # 第二次全部命中缓存，不再提交任务
    rs2 = L4.evaluate_many(reqs(3), backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert all(r['cache_hit'] for r in rs2) and len(w.processed) == 1

def test_offline_before_submit(om_root, tmp_path, fixture_metrics):
    w = FakeWorker(om_root, fixture_metrics); w.beat(age=120)
    rs = L4.evaluate_many(reqs(2), backend=qb(om_root), cache=L4.ResultCache(tmp_path))
    assert all(r['status'] == 'infra_failure' and r['l4']['failure_class'] == 'worker_offline' and r['metrics'] is None for r in rs)
    assert [p.name for p in (om_root / 'jobs').iterdir()] == ['make_eval_job.py']        # 没有排任务

def test_missing_heartbeat(om_root, tmp_path):
    r = L4.evaluate(**B02, backend=qb(om_root), cache=L4.ResultCache(tmp_path))
    assert r['l4']['failure_class'] == 'worker_offline' and r['status'] == 'infra_failure'

def test_offline_during_wait(om_root, tmp_path, fixture_metrics):
    w = FakeWorker(om_root, fixture_metrics, alive=False); w.beat()
    calls = []
    def sleep(s):
        calls.append(s); w.beat(age=100)          # 提交后执行端停了
    r = L4.evaluate(**B02, backend=L4.QueueBackend(om_root, poll_s=0, sleep=sleep), cache=L4.ResultCache(tmp_path))
    assert r['l4']['failure_class'] == 'worker_offline' and '未完成' in r['reason']

def test_client_wait_timeout(om_root, tmp_path, fixture_metrics):
    w = FakeWorker(om_root, fixture_metrics, alive=False)
    t = [time.time()]
    def clock(): return t[0]
    def sleep(s): t[0] += 100; w.beat(age=0); w.root.joinpath('status/worker.json').write_text(json.dumps(dict(epoch=t[0], state='running')))
    r = L4.evaluate(**B02, backend=L4.QueueBackend(om_root, poll_s=0, sleep=sleep, clock=clock, max_wait_s=250), cache=L4.ResultCache(tmp_path))
    assert r['l4']['failure_class'] == 'timeout' and r['metrics'] is None

@pytest.mark.parametrize('mode,job_exit,status,cls', [
    ('no_metrics', 124, 'infra_failure', 'timeout'), ('build_failed', 0, 'infra_failure', 'compile_failed'),
    ('sim_error', 0, 'infra_failure', 'sim_failed'), ('no_metrics', 0, 'infra_failure', 'sim_failed'),
    ('nan', 0, 'physical_failure', 'nonfinite'), ('override_warn', 0, 'infra_failure', 'override_rejected'),
    ('tol_mismatch', 0, 'infra_failure', 'solver_mismatch'), ('wrong_tag', 0, 'infra_failure', 'build_mismatch'),
    ('wrong_input', 0, 'infra_failure', 'input_mismatch'), ('no_override', 0, 'infra_failure', 'input_mismatch'),
    ('stale', 0, 'infra_failure', 'stale_result'), ('implausible', 0, 'physical_failure', 'implausible'),
    ('new_bad_override', 0, 'infra_failure', 'override_rejected'), ('sim_error', 1, 'infra_failure', 'sim_failed')])
def test_failure_classes(om_root, tmp_path, fixture_metrics, mode, job_exit, status, cls):
    w = FakeWorker(om_root, fixture_metrics, mode=lambda n, s: mode, job_exit=job_exit)
    r = L4.evaluate(**B02, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert (r['status'], r['l4']['failure_class']) == (status, cls) and r['metrics'] is None and r['reason']

def test_mixed_batch(om_root, tmp_path, fixture_metrics):
    bad = set()
    def mode(n, s):
        if s['scenario']['vdc_v'] == 390: bad.add(n); return 'sim_error'
        return 'ok'
    w = FakeWorker(om_root, fixture_metrics, mode=mode)
    rs = L4.evaluate_many(reqs(3), backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert [r['status'] for r in rs] == ['ok', 'infra_failure', 'ok']

def test_submit_failure(om_root, tmp_path, fixture_metrics):
    FakeWorker(om_root, fixture_metrics); (om_root / 'jobs/make_eval_job.py').unlink()
    r = L4.evaluate(**B02, backend=qb(om_root), cache=L4.ResultCache(tmp_path))
    assert r['l4']['failure_class'] == 'submit_failed' and r['status'] == 'infra_failure'

def test_two_phase_ticket(om_root, fixture_metrics):
    """提交与收集分开（云端镜像/Mac 侧 VM 场景）：collect(wait=False) 未完成返回 None。"""
    w = FakeWorker(om_root, fixture_metrics); be = qb(om_root, w)
    items = [dict(name='abc', spec=json.loads(json.dumps(dict(plant=B02['plant'], scenario=B02['scenario'], gains=B02['submission']['gains'],
                  solver={'tolerance': 1e-10}))), duration_s=.8, solver=dict(method='cvode', tolerance=1e-10), want_series=False)]
    for k in ('max_step_s',): items[0]['spec']['scenario'].pop(k)
    t = be.submit(items)
    assert be.collect(t, wait=False) is None
    w.step(); o = be.collect(t, wait=False)
    assert o[0]['status_class'] == 'ok'

def test_preexisting_results_dir_refused(om_root, tmp_path, fixture_metrics):
    """结果目录必须由本次调用新建：同名结果目录已存在（含旧 metrics.json）→ submit_failed，不读旧结果。"""
    w = FakeWorker(om_root, fixture_metrics); be = qb(om_root, w)
    old = om_root / 'results/l4-dup/x'; old.mkdir(parents=True)
    (old / 'metrics.json').write_text(json.dumps(dict(status='ok', metrics=fixture_metrics))); (old.parent / 'DONE').touch()
    t = be.submit([dict(name='x', spec={}, duration_s=.8, solver=dict(method='cvode', tolerance=1e-10), want_series=False)], job='l4-dup')
    o = be.collect(t)
    assert o[0]['status_class'] == 'submit_failed' and o[0]['metrics'] is None and '已存在' in o[0]['detail']

def test_heartbeat_running_job_not_refreshed(om_root, fixture_metrics):
    """执行端运行任务期间不刷新心跳（实测）：state=running 时按该任务 timeout_s+60 s 判定。"""
    be = qb(om_root); (om_root / 'status').mkdir(exist_ok=True)
    (om_root / 'jobs/sp-x').mkdir(); (om_root / 'jobs/sp-x/timeout_s').write_text('900\n')
    hb = lambda age, state='running', job='sp-x': (om_root / 'status/worker.json').write_text(json.dumps(dict(epoch=time.time() - age, state=state, job=job)))
    hb(300); assert be.heartbeat_ok()[0]
    hb(1000); assert not be.heartbeat_ok()[0]
    hb(300, state='idle', job=''); assert not be.heartbeat_ok()[0]
    hb(300, job='no-such-job'); assert be.heartbeat_ok()[0]          # 缺省 600 s
    hb(700, job='no-such-job'); assert not be.heartbeat_ok()[0]


# ---------------- om_integrate r3 ----------------
@pytest.mark.parametrize('mode,status,cls', [
    ('r2_rejected', 'infra_failure', 'model_rejected'), ('r2_build', 'infra_failure', 'compile_failed'),
    ('r2_simexit', 'infra_failure', 'sim_failed'), ('r2_nonfinite', 'physical_failure', 'nonfinite'),
    ('r2_rows', 'infra_failure', 'incomplete_record'), ('r2_unknown_ov', 'infra_failure', 'override_rejected'),
    ('engine_swap', 'infra_failure', 'solver_mismatch'), ('tol_mismatch', 'infra_failure', 'solver_mismatch')])
def test_r2_failure_semantics_fmu_default(om_root, tmp_path, fixture_metrics, mode, status, cls):
    """eval_case.sh r2 的失败语义（status + reason，非 0 退出码）在默认 FMU 引擎下的分类；hmax 不符、引擎不符 → solver_mismatch。"""
    w = FakeWorker(om_root, fixture_metrics, mode=lambda n, s: mode)
    r = L4.evaluate(**B02, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert (r['status'], r['l4']['failure_class']) == (status, cls) and r['metrics'] is None and r['reason']

def test_fmu_default_engine_fields(om_root, tmp_path, fixture_metrics):
    """默认引擎 = FMU：run.sh 写入 export OM_ENGINE=fmu；l4.call 记录引擎/构建/最大步长；能量、compiled、进程树 CPU 透传。"""
    w = FakeWorker(om_root, fixture_metrics)
    r = L4.evaluate(**B02, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'ok' and r['l4']['solver'] == {'method': 'rk4-segments', 'max_step_s': 2e-6}
    assert 'export OM_ENGINE=fmu' in (om_root / 'jobs' / w.processed[0] / 'run.sh').read_text()
    c = r['l4']['call']
    assert c['engine'] == 'fmu' and c['max_step_s'] == 2e-6 and c['build_tag'] == r['l4']['build_tag'] and c['compiled'] is False
    assert r['l4']['compiled_known'] and r['compiled'] is False and r['l4']['cost']['remote_cpu_s'] == 1.25
    assert r['metadata']['energy']['energy_residual_j'] == -2e-11 and r['l4_call'] is True
    r2 = L4.evaluate(**B02, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))       # 缓存命中：call 仍记录原始运行，l4_call=False
    assert r2['cache_hit'] and not r2['l4_call'] and r2['l4']['call']['from_cache'] and r2['metadata']['energy'] == r['metadata']['energy']

def test_mixed_engines_split_into_jobs(om_root, tmp_path, fixture_metrics):
    w = FakeWorker(om_root, fixture_metrics)
    rq = [dict(B02, options={'solver': {'method': 'cvode', 'tolerance': 1e-10}}), dict(B02)]
    rs = L4.evaluate_many(rq, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert [r['status'] for r in rs] == ['ok', 'ok'] and len(w.processed) == 2
    assert [r['l4']['call']['engine'] for r in rs] == ['omc', 'fmu'] and rs[0]['l4']['call']['tolerance'] == 1e-10
    assert rs[0]['l4']['cache_key'] != rs[1]['l4']['cache_key']

def test_id_reference_through_queue(om_root, tmp_path, fixture_metrics):
    """id*≠0：规格带 scenario.id_reference_a，执行端 case.override 带 idRef（输入核对通过）。"""
    w = FakeWorker(om_root, fixture_metrics)
    r = L4.evaluate(B02['plant'], B02['scenario'], {**B02['submission'], 'id_reference_a': 4.0}, backend=qb(om_root, w), cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'ok' and r['metadata']['constants']['id_reference_a'] == 4.0
    ov = next((om_root / 'results' / w.processed[0]).glob('*/case.override')).read_text()
    assert 'idRef=4.0' in ov


# ---------------- 真实执行端（原 l4/tests/test_integration.py；需要 R2_L4_OM_ROOT 指向执行端可见的 om/ 且心跳新鲜）----------------

SPEC = {"plant": {"rs_ohm": 0.11896384458799526, "ld_h": 0.002936829434833987, "lq_h": 0.002528591944960779, "psi_f_wb": 0.27788602296636306,
                  "inertia_kgm2": 0.009735283140292034, "friction_nm_per_rad_s": 0.001, "pole_pairs": 4},
        "scenario": {"vdc_v": 400, "target_speed_rpm": 803.744765247795, "ramp_s": 0.15, "load_torque_nm": 4.421371816010023, "load_time_s": 0.4,
                     "duration_s": 0.8, "iq_reference_limit_a": 18, "deadtime_s": 1e-06, "max_step_s": 2e-06},
        "gains": {"kp_d_v_per_a": 2.554029, "kp_q_v_per_a": 2.4067260000000004, "ki_current_v_per_a_s": 109.342377, "current_tracking_per_s": 900,
                  "kp_speed_a_per_rad_s": 3.5769573937783563, "ki_speed_a_per_rad": 134.13590226668836, "speed_tracking_per_s": 150}}   # om_integrate r3：默认 FMU 引擎，无 solver 段

def backend():
    root = os.environ.get('R2_L4_OM_ROOT')
    if not root: pytest.skip('未设置 R2_L4_OM_ROOT')
    be = QueueBackend(root, poll_s=2, max_wait_s=float(os.environ.get('L4_IT_WAIT', 170)), parallel=1)
    ok, why = be.heartbeat_ok()
    if not ok: pytest.skip('执行端不在线：' + why)
    return be

def test_integration_real_worker_b02():
    be = backend()
    o = be.run([dict(name='b02it', spec=SPEC, duration_s=.8, solver=dict(method='rk4-segments', max_step_s=2e-6), want_series=False)])[0]
    assert o['status_class'] == 'ok', o['detail']
    assert abs(o['metrics']['mean_speed_rpm'] - 803.7448) < 1.0 and o['build_tag'] == be.build_tag()

def test_integration_real_worker_illegal_spec_rejected_before_queue():
    be = backend()
    bad = json.loads(json.dumps(SPEC)); bad['scenario']['deadtime_s'] = 2e-6          # spec2override 自身也拒绝（黑盒校验）
    t = be.submit([dict(name='bad', spec=bad, duration_s=.8, solver=dict(method='rk4-segments', max_step_s=2e-6), want_series=False)])
    o = be.collect(t)[0]
    assert o['status_class'] == 'submit_failed' and o['metrics'] is None
    assert not (be.om_root / 'jobs' / t['job'] / 'READY').exists()
