"""公开 ABI 的独立激励；判据在 Python，候选仅在受限子进程执行。"""
import json
import math
import shutil
import tempfile
from pathlib import Path
import numpy as np
from pmsm_env.execution import command
from pmsm_env.snapshot import audit_dependencies
from pmsm_env.switching import REFERENCE

DRIVER = r'''
#include <stdio.h>
#include "pmsm_isr_adapter.h"
static int writes, trips;
static unsigned ca,cb,cc;
static void write_pwm(uint16_t a,uint16_t b,uint16_t c){writes++;ca=a;cb=b;cc=c;}
static void trip(void){trips++;}
int main(int argc,char **argv){
 FILE *f=fopen(argv[1],"r"); if(!f)return 2;
 int mode;
 while(fscanf(f,"%d",&mode)==1){
 double p[20],u[7],s[8],n[8],y[20];
 for(int j=0;j<20;j++)if(fscanf(f,"%lf",p+j)!=1)return 3;
 for(int j=0;j<7;j++)if(fscanf(f,"%lf",u+j)!=1)return 3;
 for(int j=0;j<8;j++)if(fscanf(f,"%lf",s+j)!=1)return 3;
 if(mode==0){pmsm_control_step(u,p,s,n,y);
 for(int j=0;j<20;j++)printf("%.17g ",y[j]);
 for(int j=0;j<8;j++)printf("%.17g ",n[j]);
 }else if(mode==1){
 PmsmIsrAdapter d; memcpy(d.parameters,p,sizeof(p));memcpy(d.controller_state,s,sizeof(s));
 d.write_shadow_compares=write_pwm;d.force_all_gates_off=trip;writes=trips=0;ca=cb=cc=0;
 pmsm_adc_complete(&d,u);
 printf("%d %d %u %u %u ",writes,trips,ca,cb,cc);
 for(int j=0;j<8;j++)printf("%.17g ",d.controller_state[j]);
 }else{pmsm_svpwm(u,y);for(int j=0;j<10;j++)printf("%.17g ",y[j]);}
 puts("");
 }
 fclose(f);return 0;
}
'''


def svm_expected(a, b, bus, counts, period):
    """幅值不变相电压、共模注入；独立双精度几何计算。"""
    mag = math.hypot(a, b)
    factor = min(1., bus / math.sqrt(3) / mag) if mag else 1.
    a, b = a*factor, b*factor
    phase = [a, -.5*a+math.sqrt(3)*b/2, -.5*a-math.sqrt(3)*b/2]
    common = (max(phase)+min(phase))/2
    duty = [.5+(v-common)/bus for v in phase]
    angle = math.atan2(b,a) % (2*math.pi)
    sector = min(6, int(angle/(math.pi/3))+1)
    local = angle-(sector-1)*math.pi/3
    scale = period*math.sqrt(3)*math.hypot(a,b)/bus
    t1, t2 = scale*math.sin(math.pi/3-local), scale*math.sin(local)
    return duty, sector, t1, t2, max(0., period-t1-t2), angle


def svm_ok(y, args):
    if len(y)!=10 or not np.isfinite(y).all(): return False
    a,b,bus,counts,period = args
    duty,sector,t1,t2,t0,angle = svm_expected(*args)
    # 边界 float atan2 可落在相邻扇区；按实际返回扇区重算时间，不能任意错标。
    allowed = {sector}
    boundary = round(angle/(math.pi/3))
    if abs(angle-boundary*math.pi/3)<2e-6:
        allowed |= {boundary%6+1, (boundary-1)%6+1}
    if y[6] not in allowed: return False
    local = angle-(y[6]-1)*math.pi/3
    if local < -math.pi: local += 2*math.pi
    scale=period*min(1., math.sqrt(3)*math.hypot(a,b)/bus)
    t1,t2=scale*math.sin(math.pi/3-local),scale*math.sin(local)
    return (np.allclose(y[:3],duty,atol=4e-7,rtol=0)
            and all(abs(v-round(v))<1e-9 and abs(v-d*counts)<=.501+counts*4e-7 for v,d in zip(y[3:6],duty))
            and np.allclose(y[7:10],[t1,t2,max(0.,period-t1-t2)],atol=period*2e-6,rtol=0))


def interface_checks(source):
    p0=json.loads((REFERENCE/'configuration.json').read_text())['controller_parameters']
    cases=[]; predicates=[]
    def add(group, label, mode, p, u, s, predicate):
        cases.append([mode,*p,*u,*s]); predicates.append((group,label,predicate))
    u0=[0.,0.,0.,.37,40.,400.,1.]
    s0=[1.,-2.,3.,4.,0.,0.,.37,1.]
    invalid=[]
    for idx in range(7):
        for value in [math.nan,math.inf,-math.inf,1e300,-1e300]:
            u=u0.copy();u[idx]=value;invalid.append((f'采样{idx}={value}',p0,u,s0))
    for idx,value in [(6,0.),(6,.49),(5,9.99),(5,-1.)]:
        u=u0.copy();u[idx]=value;invalid.append((f'采样{idx}={value}',p0,u,s0))
    for idx in range(20):
        p=p0.copy();p[idx]=math.nan;invalid.append((f'参数{idx}=NaN',p,u0,s0))
    for idx,value in [(0,0),(1,-1),(13,0),(14,0),(14,1.01),(15,.5),(15,65536),(16,1.5),(17,0),(18,-1)]:
        p=p0.copy();p[idx]=value;invalid.append((f'非法参数{idx}',p,u0,s0))
    for idx in range(8):
        s=s0.copy();s[idx]=math.inf;invalid.append((f'状态{idx}=Inf',p0,u0,s))
    for idx,value in [(4,-1),(4,.5),(4,p0[16]),(7,2)]:
        s=s0.copy();s[idx]=value;invalid.append((f'非法状态{idx}',p0,u0,s))
    for label,p,u,s in invalid:
        count=math.floor(p[15]/2+.5) if math.isfinite(p[15]) and 1<=p[15]<=65535 else 0
        expected=[.5]*3+[count]*3+[0.]*22
        add('protection/core',label,0,p,u,s,lambda y,e=expected: np.array_equal(y,e))
        add('protection/adapter',label,1,p,u,s,lambda y: np.array_equal(y,[0,1,0,0,0]+[0]*8))
    # 假设激励：零电流、静止编码器；速度 P 独立激励 iq*，积分初值独立激励电压矢量。
    for limit in [.75,3.7,12.,20.,27.5]:
        for demand in [-2*limit,-.31*limit,.23*limit,2*limit]:
            p=p0.copy();p[13]=limit;p[10]=1.;p[11]=p[12]=0.
            u=u0.copy();u[4]=demand
            s=[0.]*8
            expected=max(-limit,min(limit,demand))
            add('limits/current',f'峰值限流={limit},需求={demand}',0,p,u,s,
                lambda y,e=expected: len(y)==28 and np.isfinite(y).all() and abs(y[8]-e)<2e-5 and abs(y[23]-e)<2e-5)
            add('limits/current_adapter',f'峰值限流={limit},需求={demand}',1,p,u,s,
                lambda y,e=expected: len(y)==13 and np.isfinite(y).all() and y[0]==1 and y[1]==0 and abs(y[8]-e)<2e-5)
    for bus in [48.,213.,400.,570.]:
        for mod in [.17,.53,.94,1.]:
            for ratio in [.4,1.4,3.]:
                for angle in [.23,2.4,4.7]:
                    p=p0.copy();p[14]=mod;p[6]=p[7]=p[8]=p[9]=p[10]=p[11]=p[12]=0.
                    u=u0.copy();u[5]=bus;u[4]=0.
                    cap=bus*mod/math.sqrt(3);raw=cap*ratio
                    s=[raw*math.cos(angle),raw*math.sin(angle),0,0,0,0,.37,1]
                    expected=np.array(s[:2])*min(1.,1/ratio)
                    def core(y,e=expected,u=u,p=p,ratio=ratio):
                        return (len(y)==28 and np.isfinite(y).all() and np.allclose(y[10:12],e,atol=8e-5,rtol=2e-6)
                                and y[12]==(ratio>1) and svm_ok([*y[:6],*y[13:17]],[y[18],y[19],u[5],p[15],p[5]]))
                    add('limits/modulation',f'母线={bus},m={mod},需求倍数={ratio},角={angle}',0,p,u,s,core)
                    # 适配器必须传递运行时参数，输出也应与物理电压匹配。
                    theta=p[4]*u[3]+math.pi/2
                    a=math.cos(theta)*expected[0]-math.sin(theta)*expected[1]
                    b=math.sin(theta)*expected[0]+math.cos(theta)*expected[1]
                    duties=svm_expected(a,b,bus,p[15],p[5])[0]
                    add('limits/adapter',f'母线={bus},m={mod},需求倍数={ratio},角={angle}',1,p,u,s,
                        lambda y,d=duties,p=p: len(y)==13 and np.isfinite(y).all() and y[0]==1 and y[1]==0 and all(abs(c-v*p[15])<=.51 for c,v in zip(y[2:5],d)))
    for k in range(6):
        for offset in [0.,-1e-5,1e-5,.17,.52,.91]:
            angle=k*math.pi/3+offset
            for magnitude in [0.,.12,.83,1.25]:
                for bus,counts,period in [(48.,997.,5e-5),(400.,5000.,1e-4),(570.,12345.,2e-4)]:
                    r=magnitude*bus/math.sqrt(3)
                    args=[r*math.cos(angle),r*math.sin(angle),bus,counts,period]
                    add('svpwm',f'角={angle},幅值比={magnitude},母线={bus}',2,p0,args+[0,0],s0,lambda y,a=args: svm_ok(y,a))
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent,prefix='.interface-') as tmp:
        base=Path(tmp)
        for name,content in source.items(): (base/name).write_text(content)
        (base/'probe.c').write_text(DRIVER)
        (base/'inputs').write_text('\n'.join(' '.join(str(v) for v in case) for case in cases))
        compiler=shutil.which('clang')
        if not compiler: raise ValueError('需要 clang')
        audit_dependencies(compiler,base/'probe.c',base)
        command([compiler,'-std=c11','-O2','-ffp-contract=off',str(base/'probe.c'),'-lm','-o',str(base/'probe')])
        output=command([str(base/'probe'),str(base/'inputs')],timeout=15,max_output_bytes=2000000).stdout.splitlines()
    if len(output)!=len(cases): raise ValueError('接口探针输出行数不匹配')
    groups={}
    for line,(group,label,predicate) in zip(output,predicates):
        values=[float(x) for x in line.split()]
        total,failed=groups.setdefault(group,[0,[]]);groups[group][0]=total+1
        if not predicate(values): failed.append(label)
    return [{'name':name,'passed':not failed,'detail':f'独立接口激励 {total} 项，失败 {len(failed)} 项；'+('; '.join(failed[:3]) if failed else '行为符合冻结约定与公开 ABI')}
            for name,(total,failed) in groups.items()]
