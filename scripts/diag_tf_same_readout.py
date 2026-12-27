"""TF, after the result: our best design and the text students at the same read-out (development rows, exploratory)"""
import sys; sys.argv=["x"]
import numpy as np, geo_tf as M, geo_fin as F
arms=["fa","fj","wb","fs","seqkd4","gad4"]
A,st,n,ok=F.prepare({"teachers":{"cl":arms},"seeds":[0],"readout":{}},True,False); one=st.ones(); dr=st.draws(F.NB,np.random.default_rng(9700))
P={};B={}
for a in arms:
    for r in("own slots","only harm","only premortem","three"):
        f=F.fits(A,st,"cl",a,[0],F.ros(a)[r],n); P[a,r]=F.mean(st,f,*one); B[a,r]=F.mean(st,f,*dr)
def d(x,y): return {k:[round(float(v),3) for v in (P[x][k][0]-P[y][k][0],*np.percentile(B[x][k]-B[y][k],[2.5,97.5]))] for k in("total","FE","TSB")}
for r in("own slots","only harm","only premortem","three"):
    for y in("fs","gad4"): print(r,"fj -",y,d(("fj",r),(y,r)))
print("fs - seqkd4, own slots",d(("fs","own slots"),("seqkd4","own slots")),"harm",d(("fs","only harm"),("seqkd4","only harm")))
