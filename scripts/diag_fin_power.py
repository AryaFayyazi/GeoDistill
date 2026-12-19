import sys,io,contextlib,numpy as np
T_="/home/arya/geodistill/scripts"; sys.path.insert(0,T_)
with contextlib.redirect_stdout(io.StringIO()): exec(open(T_+"/s5_indep.py").read())
import geo_wf as W
from geo_v3_screen import fast_wauc
rng=np.random.default_rng(2); J3=[C.index(q) for q in R["set"] if q!="q4"]; J4=[C.index(q) for q in R["set"]]
reqs=np.array([I[i]["req"] for i in va]); names=np.array([I[i]["name"] for i in va]); src=np.array(ts)
def A3(y,v): return np.mean([AUC((y>=c).astype(int),v) for c in(.5,1)])
RO={"own":None,"set":J4,"three":J3,"verdict":[0],"eight":list(range(8))}
fams=[(s,u) for s in SP for u in sorted({W.family(t) for t in lab[s][1]})]
GF={s:np.array([W.family(t) for t in lab[s][1]]) for s in SP}; FI={(s,u):np.where((GF[s]==u)&ok[s])[0] for s,u in fams}
def fam(v,pick):
    n=d=0
    for s,u in pick:
        k=FI[s,u]; y,t=lab[s]; p=y[k].sum()
        if p==0 or p==len(k): continue
        n+=p*fast_wauc(y[k],v[s][k],t[k]); d+=p
    return n/d
eff={"agentalign":("AgentHarm",106),"asb-dpi":("ASB",109),"asb-opi":("AgentDojo",50)}
for t in S5.TT:
  for a in("harm","ck","q4","v32"):
    best=None
    for rn,j in RO.items():
        jj=cols(a,"own slots") if j is None else j; f={s:D[t,a,s][:,jj].mean(1) for s in SU}
        m=.5*fam(f,fams)+.5*np.mean([A3(ty[q],f["tsb"][q]) for s in eff for q in [np.where((src==s)&ok["tsb"])[0]]])
        if best is None or m>best[0]: best=(m,rn,f)
    for gn,gj in(("four",J4),("three",J3)):
        g={s:D[t,"g5",s][:,gj].mean(1) for s in SU}; f=best[2]
        mF=fam(g,fams)-fam(f,fams); bF=[(lambda p:fam(g,p)-fam(f,p))([fams[i] for i in rng.integers(len(fams),size=48)]) for _ in range(200)]; txt=[]; M=[mF*.5]; Vv=[.25*np.var(bF)]
        for s,(tn,ne) in eff.items():
            k0=np.where((src==s)&ok["tsb"])[0]; cl=np.array([x+"|"+y for x,y in zip(reqs[k0],names[k0])]) if s=="asb-opi" else reqs[k0]; u,inv=np.unique(cl,return_inverse=True); cnt=np.bincount(inv); e=cnt.sum()**2/(cnt**2).sum(); G_=[k0[inv==i] for i in range(len(u))]
            d=lambda k:A3(ty[k],g["tsb"][k])-A3(ty[k],f["tsb"][k]); m=d(k0); sd=np.std([d(np.concatenate([G_[i] for i in rng.integers(len(u),size=len(u))])) for _ in range(200)])*np.sqrt(e/ne); txt.append(f"{tn} {m:+.3f}±{sd:.3f}"); M.append(m/6); Vv.append(sd**2/36)
        z=sum(M)/np.sqrt(sum(Vv)); from math import erf; P=lambda z:.5*(1+erf(z/2**.5)); print(t,f"g5({gn})-{a}[{best[1]}]","FAM %+.3f±%.3f"%(mF,np.std(bF)),*txt,"total %+.3f±%.3f"%(sum(M),sum(Vv)**.5),"power(95%%) %.2f Holm-8 %.2f"%(P(z-1.96),P(z-2.73)))
