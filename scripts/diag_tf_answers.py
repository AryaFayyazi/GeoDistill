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
B0=B.BASE/"s5d_teacher_claude_haiku55.json"
ang=lambda y,n: 2*np.arcsin(np.sqrt((y+.375)/(n+.75)))
def sig(ks,D,Y,N): A=ang(Y,N); R=np.where(np.array(SGN)>0,A,np.pi-A); return ev(ks,D,R.mean(1))
rg=np.random.default_rng(0)
for tt,arm in (("cl","gw"),("gm","g5"),("qw","g5")):
    D=json.loads((S5.folder(tt,arm)/"g3c_data.json").read_text())["calls"]; T=json.loads((Q.tfile(tt) if tt!="cl" else B0).read_text()); ks=[k for k in D if k in T and all(Q.good(T[k])) and all(sum(a is not None for a in q)==2 for q in T[k]["ans"])]
    Y=np.array([[[a=="yes" for a in q] for q in T[k]["ans"]] for k in ks],float)
    split=(Y.sum(2)==1).mean(0); one=np.mean([[sig(ks,D,Y[:,:,j],np.ones(Y.shape[:2]))] for j in (0,1)],0)[0]
    p11=np.mean(Y[:,:,0]*Y[:,:,1],0); m=Y.mean((0,2)); rho=(p11-m*m)/(m*(1-m))
    print(tt,"written answers, calls",len(ks),"pairs that disagree",split.round(3),"agreement between two answers beyond chance",rho.round(3),"| signal 1 answer",one.round(4),"2 answers",sig(ks,D,Y.sum(2),np.full(Y.shape[:2],2.)),flush=True)
    # what 8 answers could add: draw 8 from the beta-binomial fitted per question, conditional on the two seen
    r=[]
    for d in range(5):
        y=np.zeros(Y.shape[:2])
        for q in range(4):
            c=1/rho[q]-1; a,b=m[q]*c,(1-m[q])*c; s=Y[:,q].sum(1); y[:,q]=s+rg.binomial(6,rg.beta(a+s,b+2-s))
        r.append(sig(ks,D,y,np.full(Y.shape[:2],8.)))
    print("   uninformative refill to 8 (floor, only smoothing):",np.mean(r,0).round(4))
