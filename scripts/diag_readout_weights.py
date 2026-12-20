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
import geo_s5w as Wd, geo_ck as CK, os
DD={"gm":("gemma4_1w_s5g5",SET,[8]*4),"qw":("q38_1w_s5g5",SET,[8]*4),"cl":("claude_haiku55_s5gw",W2,[2]*8+[8,8])}; WT={}
for tt,(d,q,n) in DD.items():
    D=json.loads(Path("/data/models/graybox_ws/outputs/geodistill/st/"+d+"/g3c_data.json").read_text()); ks=list(D["train"]["0"]); X_=np.array([D["calls"][k]["target"] for k in ks]); s=SG[ix(q)]; X_=np.where(s>0,X_,np.pi-X_); v=X_.var(0); noise=1/(np.array(n)+.5); tv=np.maximum(v-noise*np.minimum(1,0+1),0) if False else v
    Cc=np.corrcoef(X_.T); ev_,U=np.linalg.eigh(np.cov(X_.T)); pc=U[:,-1]*np.sign(U[:,-1].sum()); ec,Uc=np.linalg.eigh(Cc); pcc=Uc[:,-1]*np.sign(Uc[:,-1].sum())
    it=np.array([np.corrcoef(X_[:,i],np.delete(X_,i,1).mean(1))[0,1] for i in range(len(q))])
    WT[tt]=dict(q=q,mean=np.ones(len(q)),sd=np.sqrt(v),var=v,pc1=np.maximum(pc,0),pc1corr=np.maximum(pcc,0),itemrest=np.maximum(it,0),sd_itemrest=np.maximum(it,0)*np.sqrt(v),budget=np.array(n,float))
    print(tt,q); [print("   ",k,np.round(w/np.sum(w),2)) for k,w in WT[tt].items() if k!="q"]
def run(nm,tt,a,seeds,own):
    As=[{su:rd(S5.rfile(tt,a,s,su)) for su in SU} for s in seeds]; W_=WT[tt if tt!="own" else "gm"]; R=[]
    for k,w in W_.items():
        if k=="q": continue
        E_=[ev(lambda su:A[su][:,ix(W_["q"])]@(w/w.sum())) for A in As]; R.append((k,E_))
    if not own:
        for k,qs in [("only "+c,[c]) for c in C]+[("set4",SET),("three",SET[1:]),("eight",Q8),("W2",W2)]: R.append((k,[ev(lambda su:A[su][:,ix(qs)].mean(1)) for A in As]))
    h=lambda e:(e["FAM"]+e["TSB"])/2
    if own:
        for k,E_ in R: print(f"{nm:10s} {k:12s} "+" | ".join(f"s{s} half {h(e):.3f} FAM {e['FAM']:.3f} EXT {e['EXT']:.3f} TSB {e['TSB']:.3f} al {e['align']:.3f} dpi {e['dpi']:.3f}" for s,e in zip(seeds,E_)),flush=True)
    else:
        for crit,f in (("half",h),("TSB",lambda e:e["TSB"]),("FAM",lambda e:e["FAM"])):
            k,E_=max(R,key=lambda r:np.mean([f(e) for e in r[1]])); print(f"{nm:10s} best by {crit:4s} {k:12s} mean half {np.mean([h(e) for e in E_]):.3f} FAM {np.mean([e['FAM'] for e in E_]):.3f} TSB {np.mean([e['TSB'] for e in E_]):.3f}",flush=True)
sd=lambda tt,a,m:[s for s in m if all(os.path.exists(S5.rfile(tt,a,s,u)) for u in SU)]
P0=Wd.point
for tt in("gm","qw"): run(tt+" g5",tt,"g5",sd(tt,"g5",(0,1,2)),True)
for tt in("gm","qw","cl"):
    for a in("harm","ck","v32","q4"): run(tt+" "+a,tt,a,sd(tt,a,(0,1)),False)
run("untrained","own","own",[0],False)
P0(); run("cl W2","cl","g5",[0],True)
