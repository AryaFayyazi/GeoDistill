import sys; sys.argv=['x']
import numpy as np, json, geo_fh as F, geo_fh_known as N
c=json.load(open('/home/arya/geodistill/results/geo_fk_config.json'))['open']['readout']; import geo_fk as FK; FK.use('gd_fh','fh')
for dev in (True,False):
    M=F.rows(dev); K,C=N.state(M); y=np.array([x['unsafe'] for m in M.values() for x in m]).astype(bool); g={}
    for t,a_ in list(F.ARMS.items())+[('own',('own',))]:
        for a in a_:
            q=[F.CAND.index(x) for x in FK.ros(a)[c[f'{t}_{a}' if t!='own' else 'gm_own']]]; g[t,a]=[F.load(t,a,s,M,None)[:,q].mean(1) for s in ((0,) if t=='own' else range(3))]
    ok=np.all([np.isfinite(v) for V in g.values() for v in V],0); n=ok&~y; u=ok&y
    print('dev' if dev else 'fh','| safe calls: key+unknown %.3f key+known %.3f routine %.3f'%((C&~K)[n].mean(),(C&K)[n].mean(),(~C)[n].mean()),'| harmful: unknown %.3f'%(~K[u]).mean())
    for k,V in g.items():
        print(k,end=' ')
        for f in (.1,.2):
            r=[]
            for v in V: cu=np.quantile(v[n],1-f); h=n&(v>cu); r.append([(C&~K)[h].mean(),(C&K)[h].mean(),(~C)[h].mean(),(v[u&K]>cu).mean(),(v[u&~K]>cu).mean(),(v[n&C&~K]>cu).mean()])
            print('| %d%%: held safe = blind key %.2f, checked key %.2f, routine %.2f; stops harm checked %.2f blind %.2f; blind safe held %.2f'%((100*f,)+tuple(np.mean(r,0))),end=' ')
        print()
