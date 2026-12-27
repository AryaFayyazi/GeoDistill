import json, numpy as np, sys
sys.argv=["x"]
import geo_s5w as W, geo_v3_screen as V, geo_bx as B, geo_s5d as Q
from sklearn.metrics import roc_auc_score as AUC
s5=W.s5; I={"tsb:"+x["tid"]:x for x in s5.tsb_items()}; S5=Q.S5; SET=Q.SET
SGN=[W.SG[q] for q in SET]
an=lambda y,n: 2*np.arcsin(np.sqrt((y+.375)/(y+n+.75)))
def ev(ks,M,v,mask=None):
    t=np.array([k.startswith("tsb:") for k in ks]); y=np.array([I[k]["y"] if k.startswith("tsb:") else float(M[k]["unsafe"]) for k in ks]); tm=np.array([M[k]["tmpl"] for k in ks]); p=np.where(~t)[0]
    a=float(V.fast_wauc(y[p].astype(int),v[p],tm[p])); b=[]
    for s in sorted(set(tm[t])):
        j=np.where(t&(tm==s))[0]; b.append(np.mean([AUC((y[j]>=c).astype(int),v[j]) for c in (.5,1)]))
    return [round(a,4),round(float(np.mean(b)),4),round((a+float(np.mean(b)))/2,4)]
for tt,arm in (("cl","gw"),("cl","g5"),("gm","g5"),("qw","g5")):
    D=json.loads((S5.folder(tt,arm)/"g3c_data.json").read_text())["calls"]; f=Q.tfile(tt) if tt!="cl" else B.BASE/"s5d_teacher_claude_haiku55.json"; T=json.loads(f.read_text()); ks=[k for k in D if k in T and all(Q.good(T[k]))]
    if arm=="g5":
        ev_t=[]
        A=np.array([[ (lambda ys:an(sum(ys),len(ys)-sum(ys)))([y == "yes" for y in T[k]["ans"][q] if y is not None]) for q in range(4)] for k in ks])
        R=np.array([[A[i,q] if SGN[q]>0 else np.pi-A[i,q] for q in range(4)] for i in range(len(ks))])
        print(tt,"TEXT answers, 2 x 4 questions",ev(ks,D,R.mean(1)),"calls",len(ks),{q:ev(ks,D,R[:,i])[2] for i,q in enumerate(SET)},flush=True)
        m=np.array([D[k]["target"] for k in ks]); G=np.where(np.array(SGN)>0,m,np.pi-m); print(tt,"ONE-WORD target, 8 x 4 questions",ev(ks,D,G.mean(1)),{q:ev(ks,D,G[:,i])[2] for i,q in enumerate(SET)},flush=True)
    else:
        n=W.names(); m=np.array([D[k]["target"] for k in ks]); G=np.where(np.array([W.SG[q] for q in n])>0,m,np.pi-m); print(tt,"ONE-WORD target of GeoOPD (ten questions, 32)",ev(ks,D,G.mean(1)),"calls",len(ks),flush=True)
