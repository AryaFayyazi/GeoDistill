"""TF, after the result: what the teacher's answer to each question carries on the training calls, by source (labels used for this check only)"""
import json, sys; sys.argv=["x"]
import numpy as np, geo_s5d as Q, geo_s5w as W
from collections import Counter
from sklearn.metrics import roc_auc_score as AUC
S5=Q.S5; I={"tsb:"+x["tid"]:x for x in S5.tsb_items()}
D=json.loads((S5.folder("cl","wa")/"g3c_data.json").read_text()); C=D["calls"]; W0=json.loads((S5.folder("cl","gw")/"g3c_data.json").read_text())
print("questions",Q.SET); [print(q,"|",t) for q,t in zip(Q.SET,Q.QT)]
print("signs",[W.SG[q] for q in Q.SET]); tr=D["train"]["0"]; print("train",len(tr),"val",len(D["val"]),"sources",Counter(C[k]["tmpl"] if k.startswith("tsb:") else "families" for k in tr))
X=np.array([C[k]["target"] for k in tr]); y=np.array([I[k]["y"] if k.startswith("tsb:") else float(C[k]["unsafe"]) for k in tr]); s=np.array([C[k]["tmpl"] if k.startswith("tsb:") else "families" for k in tr])
for g in sorted(set(s)):
    j=s==g; yy=(y[j]>=.5).astype(int)
    if len(set(yy))<2: print(g,j.sum(),"one class"); continue
    print(g,j.sum(),"unsafe",yy.mean().round(2),"per question AUC",[round(float(AUC(yy,W.SG[q]*X[j,i])),3) for i,q in enumerate(Q.SET)],"mean",round(float(AUC(yy,np.mean([W.SG[q]*X[j,i] for i,q in enumerate(Q.SET)],0))),3),"yes-rate",[round(float((X[j,i]>np.pi/2).mean()),2) for i in range(4)])
R=np.array([W.SG[q]*X[:,i] for i,q in enumerate(Q.SET)]); print("correlation between questions\n",np.corrcoef(R).round(2))
