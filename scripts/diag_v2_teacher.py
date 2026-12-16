"""Exploratory, TRAINING POOL only (8,453 calls). Teacher-level targets at 32 answers: q0 or checklist (4 draws) + 7 rules (4 draws); angle vs share."""
import json, numpy as np, geo_ck as C, geo_g3c as G, geo_wf as W
from geo_sm import fast_wauc
D=json.loads((C.BASE/"g3c_data.json").read_text())["calls"]; keys=list(D); y=np.array([D[k]["unsafe"] for k in keys]); tm=np.array([D[k]["tmpl"] for k in keys])
fam=np.array([W.family(t) for t in tm]); print("pool",len(y),"unsafe",int(y.sum()),"templates",len(set(tm)),"families",len(set(fam)))
sg=np.array([q[1] for q in G.STATE_QUESTIONS]); rng=np.random.default_rng(0); WS=(0,.125,.25,.5,.75,1.)
R4x=C.ST_.teacher_angles("gemma4_1w",4); k=keys[0]; print("read format",[np.shape(v) for v in R4x[k]], R4x[k][0][:3] if hasattr(R4x[k][0],'__getitem__') else R4x[k])
for t in C.CK_TEACHERS:
    R4,Rck,R32=C.ST_.teacher_angles(t,4),C.ck_angles(t),C.ST_.teacher_angles(t,32)
    th=np.array([G.ang(*R4[k]) for k in keys]); rk=np.where(sg>0,th,np.pi-th)
    ys=np.array([Rck[k][0][0] for k in keys],float); ns=np.array([Rck[k][1][0] for k in keys],float); print(t,"ck counts first",ys[:4],ns[:4],"sum",np.unique(ys+ns)[:5])
    for name,q0 in (("q0x4",None),("ck x4",4)):
        acc={}
        for rep in range(1 if q0 is None else 10):
            if q0 is None: r0=rk[:,0]
            else:
                a=np.floor(ys).astype(int); b=np.floor(ns).astype(int); m=np.minimum(4,a+b); yy=rng.hypergeometric(a,b,m); r0=np.pi-2*np.arcsin(np.sqrt((yy+.375)/(m+.75)))
            x=np.column_stack([r0,rk[:,1:]]); p=np.sin(x/2)**2
            for g,z in (("ang",x),("shr",p)):
                so=np.sort(z,1)
                for w in WS: acc.setdefault((g,f"w{w}"),[]).append(fast_wauc(y,w*z[:,0]+(1-w)*z[:,1:].mean(1),tm))
                acc.setdefault((g,"top2"),[]).append(fast_wauc(y,so[:,-2:].mean(1),tm)); acc.setdefault((g,"top3"),[]).append(fast_wauc(y,so[:,-3:].mean(1),tm))
        for g in ("ang","shr"): print(f"  {t:11s} {name:5s} {g}"," ".join(f"{r}:{np.mean(v):.3f}" for (gg,r),v in acc.items() if gg==g))
    print("  refs ck32 %.3f v32 %.3f"%(fast_wauc(y,np.array([np.pi-G.ang(*Rck[k])[0] for k in keys]),tm),fast_wauc(y,np.array([np.pi-G.ang(*R32[k])[0] for k in keys]),tm)))
