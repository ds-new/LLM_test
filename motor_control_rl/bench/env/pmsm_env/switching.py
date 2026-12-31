"""C 开关模型封装；M0 源码只读，内容寻址编译缓存仅写 vendor。"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from .params import VENDOR
from .schema import GAIN_NAMES, SWITCH_SCHEMA, validate
from .metrics import window_mean

REFERENCE=VENDOR/'pmsm_svpwm_native'
M1=VENDOR/'pmsm_m1'
INCLUDE=REFERENCE/'PMSMDrive/Resources/Include'
DEFAULTS=dict(vdc_v=400.,target_speed_rpm=3000.,ramp_s=.25,
    load_torque_nm=31.830988618379067,load_time_s=.6,duration_s=1.2,
    deadtime_s=1e-6,max_step_s=2e-6,gains={})
FLAGS=['-std=c11','-O2','-ffp-contract=off']

from .execution import command
from .snapshot import audit_dependencies
import os
import threading
BUILD_LOCK=threading.RLock()

def build(config,headers=None,library=False):
    with BUILD_LOCK: return _build(config,headers,library)

def _build(config,headers=None,library=False):
    candidate=headers is not None
    headers=INCLUDE if headers is None else Path(headers)
    files={str(p.relative_to(headers)):p.read_bytes() for p in headers.rglob('*') if p.is_file()} if candidate else {p.name:p.read_bytes() for p in [headers/'pmsm_control.h',headers/'pmsm_isr_adapter.h']}
    source=(REFERENCE/'tools/c_api.c').read_text() if library else (M1/'tools/native_sim.c').read_text()
    source=source.replace('../PMSMDrive/Resources/Include/','')
    linked_library=None
    if candidate and not library:
        linked_library,_=build(config,headers,library=True)
        source=source.replace('#include "pmsm_control.h"', '\n'.join([
            '#include <math.h>', '#include <dlfcn.h>', '#define PMSM_STATE_SIZE 8',
            'static void (*pmsm_control_step)(const double*,const double*,const double*,double*,double*);',
            'static void (*pmsm_bridge_gates)(double,double,double,double,double*);']))
        source=source.replace('int main(int argc,char **argv) {', 'int main(int argc,char **argv) {\n'
            'void *lib=dlopen("'+str(linked_library)+'",RTLD_NOW|RTLD_LOCAL); if(!lib)return 90;\n'
            '*(void**)(&pmsm_control_step)=dlsym(lib,"control_probe");\n'
            '*(void**)(&pmsm_bridge_gates)=dlsym(lib,"bridge_probe");\n'
            'if(!pmsm_control_step || !pmsm_bridge_gates)return 91;')

    parameters=json.loads((REFERENCE/'configuration.json').read_text())['controller_parameters']
    for i,k in enumerate(GAIN_NAMES,6): parameters[i]=config['gains'].get(k,parameters[i])
    generated=(REFERENCE/'tools/generated_parameters.h').read_text().split('static const')[0]
    if config.get('_plant') is not None and not library:
        m=config['_plant']
        generated=''.join(f'#define MACHINE_{key} {getattr(m,field)!r}\n' for key,field in [('RS','rs_ohm'),('LD','ld_h'),('LQ','lq_h'),('PSI','psi_f_wb'),('J','inertia_kgm2'),('B','friction_nm_per_rad_s')])
    generated+='static const double CONTROL_PARAMETERS[20]={'+','.join(map(repr,parameters))+'};\n'
    for k,v in dict(RUN_LOAD=config['load_torque_nm'],RUN_LOAD_TIME=config['load_time_s'],RUN_RAMP=config['ramp_s'],RUN_CYCLES=round(config['duration_s']/1e-4)).items():
        generated+=f'#define {k} {v!r}\n'
    files.update({'main.c':source.encode(),'generated_parameters.h':generated.encode()})
    compiler=shutil.which('clang')
    if not compiler: raise ValueError('需要 clang')
    identity=command([compiler,'--version']).stdout
    digest=hashlib.sha256(repr((FLAGS,library,identity,sys.platform)).encode()+b''.join(k.encode()+v for k,v in sorted(files.items()))).hexdigest()
    cache=(headers.parent/('build-'+digest)) if candidate else M1/'cache'/digest; executable=cache/('controller.dylib' if library else 'native_sim')
    manifest=cache/'sha256.json'
    if not candidate and manifest.is_file():
        try:
            hashes=json.loads(manifest.read_text())
            if executable.name in hashes and all((cache/k).is_file() and not (cache/k).is_symlink() and hashlib.sha256((cache/k).read_bytes()).hexdigest()==v for k,v in hashes.items()): return executable,True
        except (OSError,ValueError): pass
    cache.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        tmp=Path(tmp)
        for k,v in files.items():
            (tmp/k).parent.mkdir(parents=True,exist_ok=True)
            (tmp/k).write_bytes(v)
            (tmp/k).chmod(0o444)
        extra=(['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC']) if library else []
        audit_dependencies(compiler,tmp/'main.c',tmp)
        command([compiler,*FLAGS,*extra,str(tmp/'main.c'),'-lm','-o',str(tmp/executable.name)])
        cache.mkdir(exist_ok=True)
        for p in tmp.rglob('*'):
            if p.is_file():
                target=cache/p.relative_to(tmp);target.parent.mkdir(parents=True,exist_ok=True)
                staged=target.with_name(target.name+'.new');shutil.copy2(p,staged);os.replace(staged,target)
        hashes={str(p.relative_to(cache)):hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.rglob('*') if p.is_file() and p.name!='sha256.json'}
        staged=cache/'manifest.new';staged.write_text(json.dumps(hashes));os.replace(staged,manifest)
    return executable,False

def simulate_switching(output_dir,headers=None,*,_plant=None,**arguments):
    if headers is not None or _plant is not None:
        from .snapshot import snapshot
        with tempfile.TemporaryDirectory(prefix='pmsm-call-') as call:
            with snapshot(headers or INCLUDE) as frozen:
                target=Path(call)/'source';shutil.copytree(frozen,target)
                return _simulate_switching(output_dir,target,_plant=_plant,**arguments)
    return _simulate_switching(output_dir,None,**arguments)

def _simulate_switching(output_dir,headers=None,*,_plant=None,**arguments):
    validate(arguments,SWITCH_SCHEMA)
    config={**DEFAULTS,**arguments}
    cycles=round(config['duration_s']/1e-4)
    if abs(cycles*1e-4-config['duration_s'])>1e-10: raise ValueError('duration_s 必须为 100 us 整数倍')
    if config['duration_s']/config['max_step_s']>20_000_000: raise ValueError('积分数量保护上限为 20000000（假设）')
    executable,hit=build({**config,**({'_plant':_plant} if _plant is not None else {})},headers)
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=False)
    command([str(executable),str(output_dir),str(config['max_step_s']*1e6),str(config['deadtime_s']*1e6),str(config['target_speed_rpm']),str(config['vdc_v'])],timeout=30)
    a=np.atleast_1d(np.genfromtxt(output_dir/'control.csv',delimiter=',',names=True))
    if any(not np.isfinite(a[k]).all() for k in a.dtype.names): raise ValueError('仿真产生非有限状态')
    series={k:a[k] for k in a.dtype.names}
    series['electromagnetic_torque_nm']=a['torque_cycle_mean_nm']
    series['voltage_saturated']=a['saturated']
    energy=json.loads((output_dir/'solver-metrics.json').read_text())
    metadata={'model':'switching','config':config,'energy':energy,
        'constants':{'pwm_hz':10000,'adc_bits':12,'current_adc_range_a':40,'bus_adc_full_scale_v':600,
          'encoder_counts_per_turn':16384,'timer_period_counts':5000,'isr_latency_s':5e-6,
          'speed_loop_divider':10,'speed_filter_alpha':.25,'modulation_limit':.94,'id_reference_a':0,'iq_reference_limit_a':20},
        'column_semantics':'CONVENTIONS 11.1；转矩用周期积分均值；vd/vq 为下一周期指令，不用于功率/能量计算',
        'saturation_semantics':'全部 ISR 指令的饱和比例（每周期一次）；并非实际施加电压饱和',
        'trace_semantics':'control/adc 为完整记录；switching.csv 仅保留原 harness 的三个局部窗口'}
    summary={'mean_speed_rpm':None,'mean_torque_nm':None,'window_start_s_exclusive':1.1,'window_end_s_inclusive':1.2,
        'voltage_saturation_fraction':float(np.mean(a['saturated'])),**energy}
    if config['duration_s']>=1.2:
        summary.update(mean_speed_rpm=window_mean(a['time_s'],a['speed_rpm'],1.1,1.2),mean_torque_nm=window_mean(a['time_s'],a['torque_cycle_mean_nm'],1.1,1.2))
    return {'series':series,'metadata':metadata,'summary':summary,'artifacts':str(output_dir.relative_to(VENDOR.parent)),
            'build':{'cache_hit':hit,'key':executable.parent.name}}
