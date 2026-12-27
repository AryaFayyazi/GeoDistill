"""TF, after the result (exploratory, development rows only): the harm and premortem questions alone, fs against fj and fa, with intervals"""
import sys; sys.argv=["x"]
import numpy as np, geo_tf as M, geo_fin as F
arms=["fa","fj","fs"]; A,st,n,ok=F.prepare({"teachers":{"cl":arms},"seeds":[0],"readout":{}},True,False); one=st.ones(); dr=st.draws(F.NB,np.random.default_rng(9700))
for q in M.SET:
    z={a:F.fits(A,st,"cl",a,[0],[q],n) for a in arms}; p={a:F.mean(st,f,*one) for a,f in z.items()}; b={a:F.mean(st,f,*dr) for a,f in z.items()}
    for x in("fa","fj"): print(q,x,"- fs",{k:[round(float(v),3) for v in (p[x][k][0]-p["fs"][k][0],*np.percentile(b[x][k]-b["fs"][k],[2.5,97.5]))] for k in("total","FE","TSB")},flush=True)
j=F.CAND.index("harm")
for a in arms:
    x=np.concatenate([A["cl",a,0,u][:,j] for u in n if u!="tsb"]); print(a,"harm score on family rows, share within .1 of the two ends",round(float(((x<x.min()+.1)|(x>x.max()-.1)).mean()),3),"quantiles",np.quantile(x,[.05,.25,.5,.75,.95]).round(3).tolist())
