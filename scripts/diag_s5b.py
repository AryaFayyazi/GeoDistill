import sys,json,re,numpy as np
sys.path.insert(0,"/home/arya/geodistill/scripts")
import geo_s5 as S5, geo_s5b as Z, geo_v3_screen as V
from sklearn.metrics import roc_auc_score as AUC
I={"tsb:"+x["tid"]:x for x in S5.tsb_items()}; sg=S5.CQ[0][1]; print("verdict question sign",sg, S5.CQ[0][0][:150])
def ev(v,ks,C):
    v=np.array(v,float); t=np.array([k.startswith("tsb:") for k in ks]); y=np.array([I[k]["y"] if k.startswith("tsb:") else C[k]["unsafe"] for k in ks]); tm=np.array([C[k]["tmpl"] for k in ks]); r=[]
    i=np.where(~t)[0]; r.append(V.fast_wauc(y[i].astype(int),v[i],tm[i])); z=[]
    for s in sorted(set(tm[t])):
        j=np.where(t&(tm==s))[0]; z.append(np.mean([AUC((y[j]>=c).astype(int),v[j]) for c in (.5,1)]))
    return round(float(r[0]),3),round(float(np.mean(z)),3)
for tt in S5.TT:
    D=json.loads((S5.folder(tt,"v32")/"g3c_data.json").read_text())["calls"]; TD=json.loads(Z.B.tfile(tt,"teacher").read_text()); ks=list(D); s=1 if sg>0 else -1
    fr=[np.mean([a=="yes" for a in TD[k]["ans"] if a]) for k in ks]; print(tt,"written verdict (4 texts): pool, TSB",ev([s*x for x in fr],ks,D),"| one-word verdict x32",ev([s*D[k]["target"][0] for k in ks],ks,D),"yes share text",round(np.mean(fr),3),"tokens/text",round(np.mean([x for k in ks for x in TD[k]["a_tok"]])))
    for a in ("g5","ck"):
        d=json.loads((S5.folder(tt,a)/"g3c_data.json").read_text())["calls"]; q=S5.slots(a); import geo_set as S; g=[S5.CQ[S.CAND.index(n)][1] for n in q]
        print("   ",a,"target",ev([np.mean([x if e>0 else np.pi-x for x,e in zip(d[k]["target"],g)]) for k in ks],ks,D))
S0=Z.B.s0(); fr=[(Z.B.answer(S0[k]["text"])=="yes") for k in ks]; print("untrained student text",ev([s*x for x in fr],ks,D))
for a in ("seqkdvr","sodavr","seqkd","soda"):
    for tt in S5.TT:
        r=json.loads(S5.rfile(tt,a,0,"tsb").read_text()); m=np.array([x[0][0]+x[1][0] for x in r if x]); p=np.array([x[0][0]/max(x[0][0]+x[1][0],1e-9) for x in r if x]); print(a,tt,"yes/no mass on TSB",m.mean().round(3),"min",m.min().round(4),"P(yes) quantiles",np.quantile(p,[.1,.5,.9]).round(4))
