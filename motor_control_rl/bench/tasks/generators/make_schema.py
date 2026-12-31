"""构建静态 schema；无仿真、无隐藏数据读取。"""
import json
from pathlib import Path
from tasks.generators.common import BOUNDS,FIELDS

def obj(p,required=None):return dict(type='object',properties=p,required=list(p) if required is None else required,additionalProperties=False)
def num(a=None,b=None):return {'type':'number',**({'minimum':a} if a is not None else {}),**({'maximum':b} if b is not None else {})}
def mapping():return {'type':'object','additionalProperties':num()}
arr={'type':'array','items':num(),'minItems':2,'maxItems':2}
subtun=obj({'gains':{**obj({k:num(*b) for k,b in BOUNDS.items()},[]),'minProperties':1}})
subdes=obj({'vdc_v':num(10,600)})
subest=obj({'parameters':{**obj({k:num(1e-12,10) for k in FIELDS},[]),'minProperties':1}})
base={'version':{'const':'r2m1-v5'},'family':{'enum':['F-TUN','F-DES','F-EST']},'difficulty':{'type':'integer','minimum':1,'maximum':5},'conventions':{'type':'string'},'prompt':{'type':'string'},'hidden_data':{'type':'string','pattern':'^trusted://r2/[a-f0-9]{64}$'},'success_criteria':{'type':'string'}}
extras=[{'nominal':mapping(),'scenario':mapping(),'limits':mapping(),'gain_bounds':{'type':'object','additionalProperties':arr},'default_gains':mapping(),'parameter_mismatch_fraction':num(0,1)}, {'nominal':mapping(),'scenario':mapping(),'controller_gains':mapping(),'delta':num(0,1),'submission_bounds':{'type':'object','additionalProperties':arr},'feasibility':mapping()}, {'known':mapping(),'scenario':mapping(),'excitation':mapping(),'parameter_bounds':{'type':'object','additionalProperties':arr},'columns':{'type':'array','items':{'type':'string'},'minItems':6,'maxItems':6},'data':{'type':'array','minItems':2,'maxItems':200,'items':{'type':'array','minItems':6,'maxItems':6,'items':num()}},'relative_tolerance':num(0,1),'consistency':obj({'channels':{'type':'array','items':{'type':'string'}},'scales':{'type':'array','items':num(1e-12)},'normalized_rmse_max':num(0,1)}),'sample_semantics':{'type':'string'}}]
pubs=[]
for f,e in zip(['F-TUN','F-DES','F-EST'],extras):pubs.append(obj({**base,'family':{'const':f},**e}))
levels={'type':'array','items':{'enum':['L1','L2','L3']},'minItems':1,'uniqueItems':True}
scoring={'oneOf':[
 obj({'kind':{'const':'tuning'},'limits':mapping(),'levels':levels}),
 obj({'kind':{'const':'minimum_bus'},'levels':levels,'delta':num(0,1)}),
 obj({'kind':{'const':'estimation'},'fields':{'type':'array','items':{'enum':FIELDS},'minItems':1,'uniqueItems':True},'relative_tolerance':num(0,1),'consistency':extras[2]['consistency']})]}
hidden=obj({'plant':{**obj({k:num(1e-12) for k in FIELDS},[]),'minProperties':1},'scenarios':{'type':'array','items':mapping()},'scoring':scoring,'physics_notes':{'type':'string'}},['plant','scoring','physics_notes'])
schema={'$schema':'https://json-schema.org/draft/2020-12/schema','$defs':{'public':{'oneOf':pubs},'hidden':hidden,'submission':{'oneOf':[subtun,subdes,subest]},'tuning_submission':subtun,'design_submission':subdes,'estimation_submission':subest},**obj({'public':{'$ref':'#/$defs/public'},'hidden':{'$ref':'#/$defs/hidden'}})}
Path(__file__).with_name('schema_r2.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2))
