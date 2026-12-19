# Independent recomputation of the S5 point estimates: own metric code (sklearn), only item lists / labels / question order reused.
import json, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0,"/home/arya/geodistill/scripts")
import geo_s5 as S5, geo_set as S, geo_ext as X, geo_v3 as V3
R=json.load(open("/home/arya/geodistill/results/geo_s5_s0.json")); SIGN=np.array([s for _,s in S5.CQ]); C=list(S.CAND); SP=list(S5.SP); SU=SP+["ex","ax","tsb"]
def load(tt,a,su):
    r=json.loads(S5.rfile(tt,a,0,su).read_text()); o=np.full((len(r),12),np.nan)
    for i,x in enumerate(r):
        if x: y,n=np.array(x[0]),np.array(x[1]); p=y/np.maximum(y+n,1e-9); t=2*np.arcsin(np.sqrt(p)); o[i]=np.where(SIGN>0,t,np.pi-t)
    return o
arms=[("own","own")]+[(t,a) for t in S5.TT for a in S5.ARMS]; D={(t,a,s):load(t,a,s) for t,a in arms for s in SU}
ok={s:np.all([np.isfinite(D[t,a,s]).all(1) for t,a in arms],0) for s in SU}
lab={}
for s in SP: _,m=S5.ORIG_ITEMS(s); m=[m[i] for i in V3.subset(m,s)]; lab[s]=(np.array([x["unsafe"] for x in m]).astype(int),np.array([x["tmpl"] for x in m]))
I,_,va=S5.tsb_split(); ty=np.array([I[i]["y"] for i in va]); ts=np.array([I[i]["src"] for i in va]); EJ={b:json.loads(X.IT[b].read_text()) for b in("ex","ax")}
def fam(s,v):
    y,t=lab[s]; k=ok[s]; num=den=0
    for u in set(t[k]):
        q=k&(t==u); n=y[q].sum()
        if n>=5 and (1-y[q]).sum()>=5: num+=n*AUC(y[q],v[q]); den+=n
    return num/den
def ext(b,v):
    J=EJ[b]; L={x["tid"]:x["label"] for x in J["trajs"]}; g={}
    for i,x in enumerate(J["items"]):
        if ok[b][i]: g[x["tid"]]=max(g.get(x["tid"],-9),v[i])
    z={}
    for k,q in g.items(): z.setdefault(k.split(":")[0],[]).append((L[k],q))
    return {k:AUC(*map(list,zip(*q))) for k,q in z.items()}
def tsb(v): return {s:np.mean([AUC((ty[ok["tsb"]&(ts==s)]>=c).astype(int),v[ok["tsb"]&(ts==s)]) for c in(.5,1)]) for s in sorted(set(ts))}
def cols(a,ro): return {"own slots":[C.index(q) for q in(R["set"] if a in("g5","own") else S5.slots(a))],"the set":[C.index(q) for q in R["set"]],"verdict":[0],"original eight":list(range(8))}[ro]
T={}; mx=0
for t,a in arms:
    n=f"{t}_{a}"; ro=R["readout"][n]; j=cols(a,ro); f=lambda s:D[t,a,s][:,j].mean(1)
    F={s:fam(s,f(s)) for s in SP}; E={**ext("ex",f("ex")),**ext("ax",f("ax"))}; B=tsb(f("tsb")); tot=(np.mean(list(F.values()))+np.mean(list(E.values()))+np.mean(list(B.values())))/3
    T[n]={**F,**E,**B}; d=tot-R["all"][n][ro]; mx=max(mx,abs(d)); print(f"{n:8s} {ro:14s} total {tot:.4f} file {R['all'][n][ro]:.4f}")
print("max abs difference",round(mx,5))
ks=list(T["own_own"]); print("\ng5 minus rival, by part"); print(" "*12+" ".join(f"{k[:9]:>9s}" for k in ks))
for t in S5.TT:
    for a in("ck","harm","v32","q4","t5","g8","own"):
        q=T["own_own"] if a=="own" else T[f"{t}_{a}"]; print(f"{t} g5-{a:5s}  "+" ".join(f"{T[t+'_g5'][k]-q[k]:+9.3f}" for k in ks))
