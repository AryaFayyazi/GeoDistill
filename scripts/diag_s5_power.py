# dev bootstrap of a two-suite (FAM + TSB) and three-suite total: how often would g5 - rival pass?
import sys,io,contextlib,numpy as np
T="/home/arya/geodistill/scripts"
with contextlib.redirect_stdout(io.StringIO()): exec(open(T+"/s5_indep.py").read())
import geo_wf as W
js=[C.index(q) for q in R["set"]]; rng=np.random.default_rng(1)
fam0=ok.copy(); GF={}
for s in SP: GF[s]=np.array([W.family(t) for t in lab[s][1]])
def comp(t,a):
    ro=R["readout"][f"{t}_{a}"]; j=cols(a,ro); f={s:D[t,a,s][:,j].mean(1) for s in SU}; return f
from geo_v3_screen import fast_wauc
V={(t,a):comp(t,a) for t in S5.TT for a in("g5","harm","ck","q4","v32","t5")}
fams=[(s,u) for s in SP for u in sorted(set(GF[s]))]; reqs=np.array([I[i]["req"] for i in va]); U=sorted(set(reqs)); RI={u:np.where((reqs==u)&ok["tsb"])[0] for u in U}; FI={(s,u):np.where((GF[s]==u)&ok[s])[0] for s,u in fams}
print("families",len(fams),"requests",len(U))
def famauc(v,pick):
    # pooled within-template AUC over the picked families (weights = positives)
    num=den=0
    for s,u in pick:
        k=FI[s,u]; y,t=lab[s]; n=y[k].sum()
        if n==0 or n==len(k): continue
        num+=n*fast_wauc(y[k],v[s][k],t[k]); den+=n
    return num/den
def tsbauc(v,k): return np.mean([np.mean([AUC((ty[q]>=c).astype(int),v["tsb"][q]) for c in(.5,1)]) for s in set(ts) for q in [k[ts[k]==s]]])
out={}
for b in range(300):
    pk=[fams[i] for i in rng.integers(len(fams),size=48)]; k=np.concatenate([RI[U[i]] for i in rng.integers(len(U),size=len(U))])
    for x,v in V.items(): out.setdefault(x,[]).append((famauc(v,pk),tsbauc(v,k)))
for t in S5.TT:
    for a in("harm","ck","q4","v32","t5"):
        d=np.array(out[t,"g5"])-np.array(out[t,a]); m=d.mean(1); print(t,"g5-"+a,"FAM(48) %.3f sd %.3f | TSB %.3f sd %.3f | half/half %.3f [%.3f,%.3f] P(CI>0)~%.2f"%(d[:,0].mean(),d[:,0].std(),d[:,1].mean(),d[:,1].std(),m.mean(),*np.percentile(m,[2.5,97.5]),np.mean(m>1.96*m.std())))
