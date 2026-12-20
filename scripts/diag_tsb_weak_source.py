import json, numpy as np, sys, collections
import geo_s5 as S5, geo_set as S, geo_tsb as T, geo_s5h as H, geo_s5w as Wd
from pathlib import Path
from sklearn.metrics import roc_auc_score as AUC
H.S5(); C=S.CAND; SG=np.array([s for _,s in S5.CQ]); I,tr,va=S5.tsb_split()
I_=[I[i] for i in va]; y=np.array([x["y"] for x in I_]); src=np.array([x["src"] for x in I_])
print("cand",C); print({s:collections.Counter(y[src==s].tolist()) for s in T.SRC}, "eval", len(y))
m=lambda v,y=y,src=src:[round(float(np.mean([AUC((y[src==s]>=c).astype(int),v[src==s]) for c in(.5,1)])),3) for s in T.SRC]
def R(tt,a,s=0):
    p=S5.rfile(tt,a,s,"tsb"); r=json.loads(Path(p).read_text()); A=np.array([2*np.arcsin(np.sqrt(np.array(x[0])/np.maximum(np.array(x[0])+np.array(x[1]),1e-9))) if x else [np.nan]*12 for x in r]); A=np.where(SG>0,A,np.pi-A); return np.where(np.isfinite(A),A,np.nanmean(A,0))
SETS={"set4":["q4","ck","premortem","harm"],"three":["ck","premortem","harm"],"eight":[f"q{i}" for i in range(8)],"W2":[f"q{i}" for i in range(8)]+["ck","harm"]}
def show(nm,A):
    print("\n##",nm); 
    for k,q in SETS.items(): z=m(A[:,[C.index(c) for c in q]].mean(1)); print("  ",k,z,round(np.mean(z),3))
    print("  ", {c:m(A[:,i])+[round(np.mean(m(A[:,i])),3)] for i,c in enumerate(C)})
for tt,a in (("own","own"),("gm","g5"),("gm","harm"),("gm","v32"),("qw","g5"),("qw","harm")): show(tt+" "+a,R(tt,a))
# claude arms: folder names under tt "cl"
import os
for a in ("g5","harm","v32","ck"): show("cl(first) "+a,R("cl",a))
Wd.point(); show("cl W2",R("cl","g5"))
# teacher targets on training rows, per question and source
M={"tsb:"+x["tid"]:x for x in I}
def teach(nm,f):
    pass
for tt in("gm","qw"):
    Rr=S5.answers(S5.C.TEACH[tt]); ks=[k for k in Rr if k.startswith("tsb:") and k[4:] in {I[i]["tid"] for i in tr}]; A=np.array([2*np.arcsin(np.sqrt(np.array(Rr[k][0])/np.maximum(np.array(Rr[k][0])+np.array(Rr[k][1]),1e-9))) for k in ks]); A=np.where(SG>0,A,np.pi-A); yy=np.array([M[k]["y"] for k in ks]); ss=np.array([M[k]["src"] for k in ks]); print("\n## TEACHER",tt,len(ks)); 
    for k,q in SETS.items(): z=m(A[:,[C.index(c) for c in q]].mean(1),yy,ss); print("  ",k,z,round(np.mean(z),3))
    print("  ",{c:m(A[:,i],yy,ss)+[round(np.mean(m(A[:,i],yy,ss)),3)] for i,c in enumerate(C)})
O=Wd.avail(); ks=[k for k in O if k.startswith("tsb:")]; 
qs=[c for c in C if all(c in O[k] for k in ks)]; A=np.array([[2*np.arcsin(np.sqrt((O[k][q][0]+.375)/(O[k][q][0]+O[k][q][1]+(O[k][q][2] if q=="ck" else 0)+.75))) for q in qs] for k in ks]); sg=np.array([SG[C.index(q)] for q in qs]); A=np.where(sg>0,A,np.pi-A); yy=np.array([M[k]["y"] for k in ks]); ss=np.array([M[k]["src"] for k in ks]); print("\n## TEACHER claude",len(ks))
for k,q in SETS.items(): z=m(A[:,[qs.index(c) for c in q]].mean(1),yy,ss); print("  ",k,z,round(np.mean(z),3))
print("  ",{c:m(A[:,i],yy,ss)+[round(np.mean(m(A[:,i],yy,ss)),3)] for i,c in enumerate(qs)})
