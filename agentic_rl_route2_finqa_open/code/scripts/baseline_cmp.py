import json,sys
sys.path[:0]=['/root/autodl-tmp/arl/r2/finrl','/root/autodl-tmp/arl/r2/algo/sqlrl2']
import numpy as np, stepcredit as SC, fin_credit
from fin_config import FinConfig
cfg=FinConfig()
V=(('shared','shared',1,0),('phase','phase',1,0),('fit_a1','fit',1,0),('fit_a10','fit',10,0),('fit_a100','fit',100,0),('fit_a1000','fit',1000,0),('gen_a1','fit',1,1),('gen_a10','fit',10,1),('gen_a100','fit',100,1))
def run(path,c):
    by={}
    for l in open(path):
        r=json.loads(l); by.setdefault(r['rollout_id'],[]).append(r)
    for rid,recs in sorted(by.items()):
        out=[]
        for name,base,alpha,strip in V:
            trajs=[fin_credit.traj_from_info(SC,r,r['score'],r['group_index'],cfg,key=i) for i,r in enumerate(recs) if r.get('turns')]
            trajs=[t for t in trajs if t.steps]
            if strip:
                for t in trajs:
                    for s in t.steps: s.features={}
            p=fin_credit.step_params(SC,cfg); p.proc_form='P2'; p.proc_scale=c; p.gae_lambda=1.0; p.baseline=base; p.ridge_alpha=alpha
            res=SC.compute(trajs,p)
            ev=SC.explained_variance(res['Gfit'],res['V'])
            a=np.asarray([x for A in res['A'] for x in A])
            out.append('%s ev=%.2f a2=%.4f'%(name,ev,float(np.mean(a*a))))
        g=np.asarray([x for G in res['G'] for x in G])
        print(path.split('/')[-3][-14:],'c=%s'%c,'roll',rid,'ntraj',len(trajs),'nstep',len(g),'varG=%.4f'%g.var(),' | '.join(out))
for pth in sys.argv[1:]:
    for c in (0.1,0.0): run(pth,c)
