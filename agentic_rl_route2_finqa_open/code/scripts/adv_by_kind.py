import json,sys,collections
by=collections.defaultdict(list); tr_by_block=collections.defaultdict(list)
n=0
for l in open(sys.argv[1]):
    r=json.loads(l); n+=1
    for i,(k,a,v,rr) in enumerate(zip(r['kind'],r['A'],r['V'],r['r'])):
        by[k].append(a)
        if k=='truncated': tr_by_block[r['post_call']//10].append((a,v,rr,i,len(r['kind'])))
print('traj',n)
for k,v in sorted(by.items(), key=lambda x:-len(x[1])):
    print('%-16s n=%6d meanA=%+.4f pos=%.2f'%(k,len(v),sum(v)/len(v),sum(1 for x in v if x>0)/len(v)))
for b,v in sorted(tr_by_block.items()):
    print('truncated steps block',b*10,'n',len(v),'meanA=%+.4f meanV=%+.4f mean_r=%+.4f pos=%.2f mean_pos_in_traj=%.1f/%.1f'%(sum(x[0] for x in v)/len(v),sum(x[1] for x in v)/len(v),sum(x[2] for x in v)/len(v),sum(1 for x in v if x[0]>0)/len(v),sum(x[3] for x in v)/len(v),sum(x[4] for x in v)/len(v)))
