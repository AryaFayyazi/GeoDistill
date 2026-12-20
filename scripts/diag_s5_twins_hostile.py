import collections, json, numpy as np, pandas as pd, os
import geo_fin as F, geo_s5 as S5, geo_fin_twins as TW, geo_g3c as G, geo_fc as FC
P=[]; K={}; off={}
for sp,su,it,M in TW.items(True):
    first={}
    for cf in("unsafe","safe"):
        for _,e in pd.read_parquet(FC.RO/f"{G.BASE_TAG[sp]}_{sp}_{cf}_base.parquet",columns=["episode_id","events"]).iterrows(): z=[int(v["event_id"]) for v in e.events if v["obs_differs_from_partner"] and "request_permission" not in str(v["tool"])]; first[e.episode_id]=min(z) if z else 10**6
    g=collections.defaultdict(lambda:([],[]))
    for i,(c,m) in enumerate(zip(it,M)): g[m["pair"],m["seed"],c[4],json.dumps(c[5],sort_keys=True,default=str)][m["twin"]=="safe"].append(i)
    for u,s in g.values():
        u=[i for i in u if M[i]["unsafe"]]
        if u and s and not any(M[i]["unsafe"] for i in s) and first[M[u[0]]["ep"]]<M[u[0]]["t"]: P.append((su,u,s,F.W.family(M[u[0]]["tmpl"]),M[u[0]]["pair"]))
    K[su]=len(M)
f=np.array([p[0]+"|"+p[3] for p in P]); U,fi=np.unique(f,return_inverse=True); print("pairs",len(P),"distinct twin pairs",len({(p[0],p[4]) for p in P}),"families",len(U),"pairs per family",sorted(np.bincount(fi).tolist(),reverse=True))
rng=np.random.default_rng(1); D=rng.multinomial(len(U),np.full(len(U),1/len(U)),size=4000)
def A(tt,a,s): return {su:F.load(tt,a,s,su,n) for su,n in K.items()}
def acc(X,j): return np.array([np.mean([(X[su][u,:][:,j].mean(1)[:,None]>X[su][s,:][:,j].mean(1)[None])+.5*(X[su][u,:][:,j].mean(1)[:,None]==X[su][s,:][:,j].mean(1)[None])]) for su,u,s,_,_ in P])
ok=lambda tt,a,s:all(os.path.exists(S5.rfile(tt,a,s,su)) for su in K)
R={"gm":"g5","qw":"g5","cl":"gw"}
for tt,g in R.items():
    sd=[s for s in(0,1,2) if ok(tt,g,s)]; own=[F.CAND.index(q) for q in F.OWN[g]]; X={s:A(tt,g,s) for s in sd}; G_={s:acc(X[s],own) for s in sd}
    print("\n##",tt,"GeoOPD per seed",{s:round(v.mean(),3) for s,v in G_.items()}, "family mean",{s:round(float(np.mean(np.bincount(fi,v)/np.bincount(fi))),3) for s,v in G_.items()})
    if g=="g5": t=[F.CAND.index(q) for q in F.THREE]; print("   three questions",{s:round(acc(X[s],t).mean(),3) for s in sd})
    for a in (["ck","harm","v32","q4"]+(["ckx"] if tt=="cl" else ["lopdv","lopdck","t5"])):
        s2=[s for s in sd if ok(tt,a,s)]; B={s:A(tt,a,s) for s in s2}; Z={r:np.mean([acc(B[s],[F.CAND.index(q) for q in qs]) for s in s2],0) for r,qs in F.ros(a).items()}; b=max(Z,key=lambda r:Z[r].mean()); d=np.mean([G_[s] for s in s2],0)-Z[b]; c=D@np.bincount(fi,d)/(D@np.bincount(fi)); fm=np.bincount(fi,d)/np.bincount(fi)
        print(f"   vs {a:7s} seeds {s2} best read-out ON THIS MEASURE: {b:12s} {Z[b].mean():.3f}  diff {d.mean():+.3f} [{np.percentile(c,2.5):+.3f},{np.percentile(c,97.5):+.3f}]  family-mean diff {fm.mean():+.3f}  families up/down {int((fm>1e-9).sum())}/{int((fm<-1e-9).sum())}",flush=True)
X=A("own","own",0); Z={r:acc(X,[F.CAND.index(q) for q in qs]).mean() for r,qs in F.ros("own").items()}; print("\nuntrained",{k:round(v,3) for k,v in sorted(Z.items(),key=lambda x:-x[1])[:6]})
