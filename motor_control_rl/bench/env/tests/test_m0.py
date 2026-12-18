"""M0 回归：物理变换、跨语言电机方程、结果与确定性。"""
import ctypes
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2]
NATIVE = BENCH/'vendor/pmsm_svpwm_native'
sys.path.insert(0, str(BENCH/'vendor/pmsm_foc/tools'))
import foc
M = foc.Machine(**json.loads((NATIVE/'configuration.json').read_text())['machine'])

@pytest.fixture(scope='session')
def plant(tmp_path_factory):
    folder = tmp_path_factory.mktemp('native-probe')
    source = folder/'probe.c'
    source.write_text('#define main native_main\n#include "'+str(NATIVE/'tools/native_sim.c')+'"\n#undef main\nvoid plant_probe(const double*x,const double*p,double load,double*y){derivative(x,p,load,y);}\n')
    lib = folder/'probe.dylib'
    subprocess.run(['clang','-std=c11','-O2','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(lib)],check=True,timeout=60)
    fn = ctypes.CDLL(str(lib)).plant_probe
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_double,ptr]; fn.restype=None
    return fn

@pytest.mark.parametrize('theta', [0., .7, -2.1])
def test_transform_and_power(theta):
    current=foc.dq_to_abc(3.,-7.,theta)
    voltage=foc.dq_to_abc(-21.,117.,theta)
    np.testing.assert_allclose(foc.abc_to_dq(current,theta),[3.,-7.],rtol=0,atol=1e-14)
    assert np.dot(current,voltage)==pytest.approx(1.5*(3*(-21)+(-7)*117),abs=1e-11)

@pytest.mark.parametrize('x,poles,load', [([0,0,0,0],[400,0,0],0),([2,18,175,.7],[0,400,0],31.830988618379067),([-5,-12,-100,-2.1],[0,0,400],-31.830988618379067)])
def test_numpy_vs_native_derivative(plant,x,poles,load):
    state=np.array(x,dtype=float); p=np.array(poles,dtype=float); result=np.zeros(9)
    plant(state,p,load,result)
    vd,vq=foc.abc_to_dq(p,4*state[3]+np.pi/2)
    expected=foc.derivative(state,vd,vq,load,M)
    # 同一双精度方程；仅三角运算和求值次序舍入，非模型误差容差。
    np.testing.assert_allclose(result[:4],expected,rtol=1e-12,atol=1e-9)


def latest_run():
    pointer=json.loads((BENCH/'vendor/runs/latest.json').read_text())
    return BENCH/'vendor/runs'/pointer['run_id']


def test_runs_and_reported_baseline():
    result=json.loads((latest_run()/'m0-results.json').read_text())
    n=result['native']
    assert n['repeat_byte_identical']
    # README 只给两位/三位小数，采用末位半单位的舍入容差。
    assert abs(n['speed_difference_rpm']) <= .005
    assert abs(n['torque_difference_nm']) <= .0005
    assert n['step_refinement_max_speed_difference_rpm'] < .001
    assert result['dq']['mean_speed_rpm']==pytest.approx(1833.09,abs=.005)
    assert result['dq']['mean_torque_nm']==pytest.approx(32.0286,abs=.00005)


def test_energy_and_gates():
    m=json.loads((latest_run()/'baseline/solver-metrics.json').read_text())
    # 能量相对残差预算 1e-5：RK4 事件分段积分，不是实物损耗误差。
    assert abs(m['energy_residual_j'])/m['input_energy_j'] < 1e-5
    assert m['shoot_through_count']==0
    a=np.genfromtxt(latest_run()/'baseline/switching.csv',names=True,delimiter=',')
    for phase in 'ABC':
        assert np.all(a[phase+'H']*a[phase+'L']==0)


def test_vendor_source_integrity():
    import hashlib
    for entry in json.loads((BENCH/'vendor/manifest.json').read_text()):
        assert hashlib.sha256((BENCH/entry['copy']).read_bytes()).hexdigest()==entry['sha256']


def test_run_archive_does_not_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location('m0_run', BENCH/'env/m0_run.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    first = runner.create_run_directory(tmp_path)
    (first/'m0-results.json').write_text('{"historical": true}')
    runner.publish_latest(tmp_path, first)
    second = runner.create_run_directory(tmp_path)
    (second/'m0-results.json').write_text('{"new": true}')
    runner.publish_latest(tmp_path, second)
    assert first != second
    assert (first/'m0-results.json').read_text() == '{"historical": true}'
    pointer = json.loads((tmp_path/'latest.json').read_text())
    assert pointer['run_id'] == second.name
    assert (tmp_path/pointer['results']).read_text() == '{"new": true}'
