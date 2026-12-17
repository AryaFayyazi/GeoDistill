import json, numpy as np
from sklearn.isotonic import IsotonicRegression
O='/data/models/graybox_ws/outputs/geodistill/teacher_reads_'
rng=np.random.default_rng(1)
def ld(n): return json.load(open(O+n+'.json'))
import os
for T in ('gemma4_1w','q38_1w'):
    d='q8uab'
    P=ld(f'{d}_{T}'); S=ld(f'{d}_{T}_s4'); V=ld(f'{d}_{T}_s32'); ks=sorted(set(P)&set(S)&set(V)); print('==',T,len(ks),'nq prob',len(P[ks[0]][0]))
    py=np.array([P[k][0][:8] for k in ks]); pn=np.array([P[k][1][:8] for k in ks]); p=py/(py+pn)
    y4=np.array([S[k][0][:8] for k in ks])-.375; n4=np.array([S[k][1][:8] for k in ks])-.375
    y32=np.array([V[k][0][0] for k in ks])-.375; n32=np.array([V[k][1][0] for k in ks])-.375
    def unexplained(y,m,p):
        g=(m==m.max())&(p>.05)&(p<.95); f=y[g]/m[g]; iso=IsotonicRegression().fit(p[g],f).predict(p[g]); s=rng.binomial(int(m.max()),p[g])/m.max(); isos=IsotonicRegression().fit(p[g],s).predict(p[g])
        return g.sum(), ((f-iso)**2).mean(), ((s-isos)**2).mean()
    print(' noise left after the model probability is known: verdict x32  n %d real %.5f independent %.5f'%unexplained(y32,y32+n32,p[:,0]))
    for q in (0,1,4): print(f'  q{q} x4 n %d real %.5f independent %.5f'%unexplained(y4[:,q],(y4+n4)[:,q],p[:,q]))
    # cross-question noise correlation
    r=(y4-(y4+n4)*p); z=r/np.sqrt(np.maximum((y4+n4)*p*(1-p),1e-9)); 
    for a,b in ((0,1),(0,4),(1,4)):
        g=((p[:,[a,b]]>.1)&(p[:,[a,b]]<.9)).all(1); print(f'  noise correlation q{a},q{b}: {np.corrcoef(z[g,a],z[g,b])[0,1]:+.2f} n={g.sum()}')
