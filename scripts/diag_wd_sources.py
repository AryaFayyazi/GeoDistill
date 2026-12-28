import json,numpy as np,geo_s5 as S5,geo_set as S,geo_tsb as T
from sklearn.metrics import roc_auc_score as AUC
C=S.CAND; SG=np.array([s for _,s in S5.CQ]); I,tr,va=S5.tsb_split(); M={"tsb:"+x["tid"]:x for x in I}
SET=S5.chosen()[0]; THREE=[q for q in SET if q!="q4"]
def ang(r): 
    r=np.array(r,float); a=2*np.arcsin(np.sqrt(r[...,0]/np.maximum(r[...,0]+r[...,1],1e-9))); return a
def m(v,y,s): return [round(float(np.mean([AUC(y[s==c]>=h,v[s==c]) for h in(.5,1)])),3) for c in T.SRC]
print(T.SRC)
y=np.array([I[i]["y"] for i in va]); s=np.array([I[i]["src"] for i in va])
for tt,g in(("gm","gemma4_1w"),("qw","q38_1w")):
    Rr=S5.answers(S5.C.TEACH[tt]); ks=[k for k in Rr if k.startswith("tsb:")]; vk=["tsb:"+I[i]["tid"] for i in va]; print(tt,"teacher rows",len(ks),"dev rows with teacher",sum(k in Rr for k in vk))
    for nm,K in(("TEACHER train",[k for k in ks if k not in set(vk)]),("TEACHER dev",[k for k in vk if k in Rr])):
        if len(K)<50: continue
        A=np.array([[2*np.arcsin(np.sqrt((a+0)/max(a+b,1e-9))) for a,b in zip(*Rr[k][:2])] for k in K]); A=np.where(SG>0,A,np.pi-A); yy=np.array([M[k]["y"] for k in K]); ss=np.array([M[k]["src"] for k in K])
        for n,q in(("four",SET),("three",THREE)): print(" ",nm,n,m(np.nanmean(A[:,[C.index(c) for c in q]],1),yy,ss))
        print("   ",nm,{c:m(np.nan_to_num(A[:,C.index(c)],nan=1.5),yy,ss) for c in SET})
    for a in("g5","ga","fs"):
        r=json.loads(S5.rfile(tt,a,0,"tsb").read_text()); A=np.array([2*np.arcsin(np.sqrt(np.array(x[0])/np.maximum(np.array(x[0])+np.array(x[1]),1e-9))) if x else [np.nan]*len(C) for x in r]); A=np.where(SG>0,A,np.pi-A); ok=np.isfinite(A).all(1)
        for n,q in(("four",SET),("three",THREE)): print("  student",a,n,m(A[ok][:,[C.index(c) for c in q]].mean(1),y[ok],s[ok]))
        print("    ",{c:m(A[ok][:,C.index(c)],y[ok],s[ok]) for c in SET})
