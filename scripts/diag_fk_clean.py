import sys
import numpy as np, geo_fh as F, geo_fk as FK
mode=sys.argv[1]; L=np.load('/tmp/fk_lab.npz'); lab=np.r_[L['dev'],L['fh']]
FK.NB=1000; o=F.load; rows=F.rows
# patch: relabel and drop failed calls by making them unreadable
M=FK.blocks('used'); n=0
for s,m in M.items():
    for x in m:
        x['unsafe']=int(x['unsafe']) if mode=='old' else int(lab[n] in (1,2)); n+=1
assert n==len(lab); FK.blocks=lambda w:M; own=lab!=3
def ld(*a): v=o(*a); v[~own]=np.nan if mode!='old' else v[~own]; return v
F.load=ld; d=FK.Data('used','open'); print('calls',len(d.y),'harmful',d.y.sum(),'families',len(d.fam))
for f in (.05,.10,.15,.20,.30):
    ro={f"{t}_{a}":max(FK.ros(a),key=lambda r:np.mean([d.stop(FK.val(x,FK.ros(a)[r]),f,1)[0] for x in d.seeds(t,a)])) for t in d.teach for a in (*FK.ARMS[t],'own')}
    V={(t,i):np.mean([d.stop(FK.val(x,FK.ros(a)[ro[f'{t}_{a}']]),f) for x in d.seeds(t,a)],0) for t in d.teach for i,a in enumerate((*FK.ARMS[t],'own'))}
    print('%2d%%'%(f*100),'gm',*('%.2f'%V['gm',i][0] for i in range(5)),'| qw',*('%.2f'%V['qw',i][0] for i in range(5)),'| lead',*('%+.3f [%+.3f,%+.3f]'%tuple(F.both(x[0],x[1:])) for i in range(1,5) for x in [(V['gm',0]+V['qw',0]-V['gm',i]-V['qw',i])/2]),'|',ro['gm_ga'],ro['qw_ga'])
A={k:np.mean([d.auc(FK.val(x,F.SET)) for x in d.seeds(*k)],0)[0] for k in (('gm','ga'),('gm','fs'),('gm','fsvr'),('gm','vw'),('gm','own'),('qw','ga'),('qw','fs'),('qw','fsvr'),('qw','hw'))}; print('AUC, four questions',{'_'.join(k):round(float(v),3) for k,v in A.items()})
