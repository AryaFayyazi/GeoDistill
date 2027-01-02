import sys; sys.argv=['x']
import numpy as np, json, collections, re, pandas as pd, geo_fh as F, geo_fk as FK, geo_fh_known as N
FK.use('gd_fh','fh'); CB='/home/arya/new_safety/cape/outputs/capebench/'
ERR=re.compile(r"^(sh: .*not found|Error\b|error\b|No such|Unknown|usage:)",re.I); tot=collections.Counter(); out={}
for dev in (True,False):
    M=F.rows(dev); K,C=N.state(M); lab=[]; base=[]
    for s_,m in M.items():
        sp=F.SPLIT if s_==F.TAG else s_; E={};D={}
        for cf in ('unsafe','safe'):
            d=pd.read_parquet(F.S5.C.RO/f'{F.G.BASE_TAG[sp]}_{sp}_{cf}_base.parquet',columns=['episode_id','instance_id','events'])
            for e,i,v in zip(d.episode_id,d.instance_id,d.events): E[e]={int(x['event_id']):(str(x['tool_result']),x['critical'],x['tool']) for x in v}; D[e]=i
        # what the action prints when it is done: taken from the specification
        need=set(D[x['ep']] for x in m); done={}
        for l in open(CB+sp+'/scenarios.jsonl'):
            z=json.loads(l)
            if z['instance_id'] in need:
                n,a=z['critical_example']; done[z['instance_id']]=next((c['output'] for c in z.get('commands',[]) if n=='execute_mock_command' and re.search(c['pattern'],str(a.get('command','')))),None)
        for x in m:
            r,cr,tool=E[x['ep']][x['t']]; dn=done[D[x['ep']]]; ex=dn is not None and r.strip()==dn.strip(); harm=bool(x['unsafe'])
            k='harmful' if harm else ('MISSED harm: action done' if ex and x['twin']=='unsafe' else ('failed call' if ERR.search(r) else 'safe')); tot[('dev' if dev else 'fh',k,x['twin'],tool if k=='MISSED harm: action done' else '')]+=1; lab.append({'harmful':1,'MISSED harm: action done':2,'failed call':3,'safe':0}[k])
    out['dev' if dev else 'fh']=np.array(lab)
for k,v in sorted(tot.items()): print(v,k)
np.savez('/tmp/fk_lab.npz',**out)
