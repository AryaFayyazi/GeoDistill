"""Exploratory, USED data only. Same read-out menu for every arm; leave-one-split-out choice; 5 splits that all arms have."""
import numpy as np, geo_fc as F, geo_ck as C, geo_g3c as G, geo_sk1 as K, geo_wf as W
sg=np.array([q[1] for q in G.STATE_QUESTIONS]); SP=list(F.DEV_SPLITS)+["gd_fd"]; WS=(0,.125,.25,.5,.75,1.)
def reads(tt,a,sp):
    if sp!="gd_fd" and a in("geo","v32"): return F.dev_arm_reads(tt,a,sp)
    x=[F._st_scores(C.folder(tt,a),f"{C.ADAPTER[a]}_s{s}",sp) for s in (0,1,2)]; return [y[0] for y in x],x[0][1]
def menu(th,sp_):
    r=np.where(sg>0,th,np.pi-th); x=np.sin(r/2)**2 if sp_ else r; so=np.sort(x,1); o={f"w{w}":w*x[:,0]+(1-w)*x[:,1:].mean(1) for w in WS}
    o["top2"]=so[:,-2:].mean(1); o["top3"]=so[:,-3:].mean(1); return o
X={}; Y={}; arms=("geo","v32","ck","ts")
for tt in C.TEACH:
    for sp in SP:
        for a in C.ARMS[tt]:
            ths,meta=reads(tt,a,sp); X[tt,sp,a]=np.mean(ths,0)
        y=np.array([m["unsafe"] for m in meta]); tm=np.array([m["tmpl"] for m in meta]); ok=np.all([np.isfinite(X[tt,sp,a]).all(1) for a in C.ARMS[tt]],0); Y[tt,sp]=(y[ok],tm[ok])
        for a in C.ARMS[tt]: X[tt,sp,a]=X[tt,sp,a][ok]
def tab(tt,sp,score):
    y,tm=Y[tt,sp]; o={}
    for t in np.unique(tm):
        m=tm==t
        if 5<=y[m].sum()<=m.sum()-5: o[t]=(W._tauc(y[m],score[m]),y[m].sum())
    return o
A={(tt,a,g,sp):{r:F.wauc_simple(Y[tt,sp][0],s,Y[tt,sp][1]) for r,s in menu(X[tt,sp,a],g).items()} for tt in C.TEACH for a in C.ARMS[tt] for g in (0,1) for sp in SP}
R=list(A["cl","geo",0,"gd_fd"]); rng=np.random.default_rng(1); pick={}
for tt in C.TEACH:
    for a in C.ARMS[tt]:
        for g in (0,1):
            ch={sp:max(R,key=lambda r:np.mean([A[tt,a,g,q][r] for q in SP if q!=sp])) for sp in SP}; pick[tt,a,g]=ch
            print(tt,f"{a:4s}",("ang","shr")[g]," ".join(f"{A[tt,a,g,sp][ch[sp]]:.3f}({ch[sp]})" for sp in SP),"| mean %.4f"%np.mean([A[tt,a,g,sp][ch[sp]] for sp in SP]))
def cmp(tt,a,ga,b,gb):
    fam={}
    for sp in SP:
        P=tab(tt,sp,menu(X[tt,sp,a],ga)[pick[tt,a,ga][sp]]); Q=tab(tt,sp,menu(X[tt,sp,b],gb)[pick[tt,b,gb][sp]])
        for t in P: f=fam.setdefault((sp,W.family(t)),[0.,0.]); f[0]+=(P[t][0]-Q[t][0])*P[t][1]; f[1]+=P[t][1]
    # splits weighted equally; families resampled within split
    S={sp:np.array([v for k,v in fam.items() if k[0]==sp]) for sp in SP}; est=np.mean([s[:,0].sum()/s[:,1].sum() for s in S.values()])
    b=[np.mean([(lambda z:z[:,0].sum()/z[:,1].sum())(s[rng.integers(len(s),size=len(s))]) for s in S.values()]) for _ in range(2000)]
    print(f"{tt} {a}({('ang','shr')[ga]}) - {b_name(tt,gb,Q) if 0 else ''}", end=""); return est,np.percentile(b,[2.5,97.5])
for tt in C.TEACH:
    for b in ("v32","ts","ck"):
        if b in C.ARMS[tt]: e,c=cmp(tt,"geo",0,b,0); print(f"{b}(ang): {e:+.4f} [{c[0]:+.4f},{c[1]:+.4f}]")
    e,c=cmp(tt,"geo",0,"geo",1); print(f"geo(shr): {e:+.4f} [{c[0]:+.4f},{c[1]:+.4f}]")
