"""M0 固定基准复现；只从 vendor 读取源码，只向 vendor 写结果。"""
from pathlib import Path
from datetime import datetime, timezone
import os
import json
import subprocess
import sys
import time
import numpy as np

BENCH = Path(__file__).resolve().parents[1]
NATIVE = BENCH / 'vendor/pmsm_svpwm_native'
FOC = BENCH / 'vendor/pmsm_foc'
sys.path.insert(0, str(FOC / 'tools'))
import foc


def create_run_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    while True:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        folder = root / run_id
        try:
            folder.mkdir()  # 排他创建：时间戳冲突也不复用旧目录。
            return folder
        except FileExistsError:
            continue


def publish_latest(root, folder):
    pointer = dict(run_id=folder.name, results=f'{folder.name}/m0-results.json')
    temporary = root / ('.latest-' + folder.name + '.json')
    temporary.write_text(json.dumps(pointer, indent=2) + '\n')
    os.replace(temporary, root / 'latest.json')


def run():
    folder = create_run_directory(BENCH / 'vendor/runs')
    timings = {}
    def command(name, argv):
        start = time.perf_counter()
        argv = list(map(str, argv))
        p = subprocess.run(argv, cwd=folder, capture_output=True, text=True, timeout=120)
        timings[name] = time.perf_counter() - start
        (folder / (name + '.log.json')).write_text(json.dumps(dict(
            argv=argv, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr,
            wall_s=timings[name]), indent=2) + '\n')
        p.check_returncode()
        return p.stdout
    flags = ['clang', '-std=c11', '-O2', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror']
    command('compile_native_wall_s', flags + [NATIVE/'tools/native_sim.c', '-o', folder/'native_sim'])
    command('compile_c_api_wall_s', flags + ['-shared', '-fPIC', NATIVE/'tools/c_api.c', '-o', folder/'libcontrol.dylib'])
    for name in ['baseline', 'repeat', 'step_1us']:
        out = folder/name
        out.mkdir(exist_ok=True)
        command(name+'_wall_s', [folder/'native_sim', out, 1 if name=='step_1us' else 2, 1, 3000, 400, 0])
    a = np.genfromtxt(folder/'baseline/control.csv', names=True, delimiter=',')
    fine = np.genfromtxt(folder/'step_1us/control.csv', names=True, delimiter=',')
    tail = a['time_s'] > 1.1
    speed = float(a['speed_rpm'][tail].mean())
    torque = float(a['torque_cycle_mean_nm'][tail].mean())
    settings = json.loads((FOC/'simulation/settings.json').read_text())
    machine = foc.Machine(**settings.pop('machine'))
    settings = {k:v for k,v in settings.items() if k in ('bus_v','target_rpm','duration_s','ramp_s','load_time_s','load_nm','current_limit_a','control_step_s','substeps')}
    start = time.perf_counter()
    dq = foc.simulate(machine, **settings)
    timings['dq_simulate_wall_s'] = time.perf_counter()-start
    np.savetxt(folder/'m0-time-history.csv', dq, delimiter=',', header=','.join(foc.COLUMNS), comments='')
    dtail = dq[:,0]>1.1
    summary = dict(
        run_id=folder.name,
        input=dict(vdc_v=400, target_speed_rpm=3000, duration_s=1.2, load_torque_nm=settings['load_nm'], load_time_s=.6, deadtime_s=1e-6, max_step_s=2e-6),
        timings=timings,
        native=dict(mean_speed_rpm=speed, mean_torque_nm=torque, mean_endpoint_torque_nm=float(a['torque_nm'][tail].mean()),
          readme_speed_rpm=1681.31, readme_torque_nm=32.006,
          speed_difference_rpm=speed-1681.31, torque_difference_nm=torque-32.006,
          step_refinement_max_speed_difference_rpm=float(np.max(abs(a['speed_rpm']-fine['speed_rpm']))),
          repeat_byte_identical=all((folder/'baseline'/p).read_bytes()==(folder/'repeat'/p).read_bytes() for p in ['control.csv','switching.csv','adc-replay.csv','solver-metrics.json'])),
        dq=dict(mean_speed_rpm=float(dq[dtail,foc.COLUMNS.index('speed_rpm')].mean()),mean_torque_nm=float(dq[dtail,foc.COLUMNS.index('electromagnetic_torque_nm')].mean())),
        compiler=command('compiler_version_wall_s',['clang','--version']).strip(),
        numpy_version=np.__version__, python_version=sys.version)
    (folder/'m0-results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    publish_latest(folder.parent, folder)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__ == '__main__':
    run()
