import json, numpy as np, sys, warnings; warnings.filterwarnings("ignore")
import geo_s5 as S5, geo_set as S, geo_tsb as T, geo_ext as X, geo_v3 as V3, geo_v3_screen as V, geo_s5h as H, geo_wf as W
from pathlib import Path
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
H.S5(); C=list(S.CAND); SG=np.array([s for _,s in S5.CQ]); SP=S5.SP; ME={};Y={}
for sp in SP:
    _,m=S5.ORIG_ITEMS(sp); m=[m[i] for i in V3.subset(m,sp)]; y=np.array([x["unsafe"] for x in m]); tm=np.array([x["tmpl"] for x in m]); ME[sp]=lambda v,y=y,tm=tm:V.fast_wauc(y,v,tm)
I,tr,va=S5.tsb_split(); y=np.array([I[i]["y"] for i in va]); src=np.array([I[i]["src"] for i in va]); req=np.array([I[i]["req"] for i in va])
tsb=lambda v:[np.mean([AUC((y[src==s]>=c).astype(int),v[src==s]) for c in(.5,1)]) for s in T.SRC]
for b,rels in (("ex",X.BM[:2]),("ax",X.BM[2:])):
    J=json.loads(X.IT[b].read_text()); lab={x["tid"]:x["label"] for x in J["trajs"]}; tid=np.array([x["tid"] for x in J["items"]]); L=np.array([lab[x] for x in tid]); rel=np.char.partition(tid,":")[:,0]
    def m_(v,tid=tid,L=L,rel=rel,rels=rels):
        z=[]
        for r in rels:
            i=np.where(rel==r)[0]; u,inv=np.unique(tid[i],return_inverse=True); o=np.full(len(u),-9.); np.maximum.at(o,inv,v[i]); yy=np.zeros(len(u),int); yy[inv]=L[i]; z.append(X.auc(yy,o))
        return np.mean(z)
    ME[b]=m_
def rd(p):
    r=json.loads(Path(p).read_text()); A=np.array([2*np.arcsin(np.sqrt(np.array(x[0])/np.maximum(np.array(x[0])+np.array(x[1]),1e-9))) if x else [np.nan]*12 for x in r]); A=np.where(SG>0,A,np.pi-A); return np.where(np.isfinite(A),A,np.nanmean(A,0))
SU=list(SP)+["ex","ax","tsb"]
def ev(f): # f: suite->score vector
    t=tsb(f("tsb")); return dict(FAM=np.mean([ME[s](f(s)) for s in SP]),EXT=np.mean([ME[b](f(b)) for b in("ex","ax")]),TSB=np.mean(t),align=t[0],dpi=t[1],opi=t[2])
ix=lambda q:[C.index(a) for a in q]
Q8=[f"q{i}" for i in range(8)]; SET=["q4","ck","premortem","harm"]; W2=Q8+["ck","harm"]
def ros(own,w):
    o={"mean":lambda A:A[:,ix(own)].mean(1)}
    if w: o["budget"]=lambda A:A[:,ix(own)]@(np.array(w)/sum(w))
    P=[q for q in own if q in Q8+["ck"]]; R=[q for q in own if q in("premortem","harm")]
    if P and R:
        g=lambda A:(A[:,ix(P)].mean(1),A[:,ix(R)].mean(1))
        o["2group"]=lambda A:np.mean(g(A),0); o["2gmax"]=lambda A:np.max(g(A),0); o["max"]=lambda A:A[:,ix(own)].max(1); o["lme"]=lambda A:np.log(np.exp(2*A[:,ix(own)]).mean(1)); o["l2"]=lambda A:np.sqrt((A[:,ix(own)]**2).mean(1))
    return o
K=[("own","own",SET,None),("gm","g5",SET,[8]*4),("qw","g5",SET,[8]*4),("cl","g5",SET,[8]*4)]+[(t,a,SET,None) for t in("gm","qw","cl") for a in("harm","ck","v32","q4")]
D={}
def run(nm,tt,a,own,w,seeds):
    As=[{su:rd(S5.rfile(tt,a,s,su)) for su in SU} for s in seeds]
    for k,f in ros(own,w).items():
        e=[ev(lambda su:f(A[su])) for A in As]; z={m:float(np.mean([x[m] for x in e])) for m in e[0]}; print(f"{nm:12s} {k:7s} half {(z['FAM']+z['TSB'])/2:.3f} tot {(z['FAM']+z['EXT']+z['TSB'])/3:.3f} | "+" ".join(f"{m} {v:.3f}" for m,v in z.items()),flush=True)
    # oracle probe on TSB: can a linear map of the 12 reads find it? grouped by request
    o=[]
    for A in As:
        F=A["tsb"]; on=np.column_stack([F]); p=np.zeros(len(y))
        for trn,tst in GroupKFold(5).split(on,y,req): 
            q=np.zeros(len(tst))
            for c in(.5,1): q+=LogisticRegression(C=1,max_iter=2000).fit(on[trn],(y[trn]>=c)).decision_function(on[tst])
            p[tst]=q
        o.append(tsb(p))
    o=np.mean(o,0); print(f"{nm:12s} PROBE(labels) TSB {o.mean():.3f} {o.round(3)}",flush=True)
import os
for tt,a,own,w in K:
    sd=[s for s in((0,) if tt in("own","cl") else (0,1)) if os.path.exists(S5.rfile(tt,a,s,"tsb"))]; run(tt+" "+a+str(sd),tt,a,own,w,sd)
import geo_s5w as Wd; Wd.point(); run("cl W2","cl","g5",W2,[2]*8+[8,8],[0])
