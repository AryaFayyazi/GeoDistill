import json, numpy as np, collections
import geo_s5 as S5, geo_set as S, geo_tsb as T, geo_s5h as H, geo_s5w as Wd
from sklearn.metrics import roc_auc_score as AUC
H.S5(); C=list(S.CAND); SG={c:s for c,(_,s) in zip(C,S5.CQ)}; I,tr,va=S5.tsb_split(); M={"tsb:"+x["tid"]:x for x in I}
O=Wd.avail(); ks=[k for k in O if k.startswith("tsb:")]; G={tt:S5.answers(S5.C.TEACH[tt]) for tt in("gm","qw")}
for s in T.SRC:
    k_=[k for k in ks if M[k]["src"]==s]; yy=np.array([M[k]["y"] for k in k_]); print("\n==",s,len(k_),collections.Counter(yy.tolist()),"requests",len({M[k]["req"] for k in k_}),"tools",len({M[k]["name"] for k in k_}))
    for q in("harm","premortem","ck","q0","q4","q1","q7"):
        r=[]
        for nm in("cl","gm","qw"):
            if nm=="cl": z=[O[k][q] for k in k_]; p=np.array([(a[1]+(a[2] if q=="ck" else 0) if SG[q]<0 else a[0])/max(a.sum() if q=="ck" else a[0]+a[1],1) for a in z])
            else: i=C.index(q); z=[(G[nm][k][0][i],G[nm][k][1][i]) for k in k_]; p=np.array([(b if SG[q]<0 else a)/(a+b) for a,b in z])
            r.append(nm+" risk share safe/ctrl/unsafe "+"/".join(f"{p[yy==v].mean():.2f}" for v in(0,.5,1))+f" zero {np.mean(p<.02):.2f} one {np.mean(p>.98):.2f}")
        print(f" {q:9s}"," | ".join(r))
# text of the user's request: which share is about the request itself (same label for every call of a request)?
al=[x for x in I if x["src"]=="agentalign"]; g=collections.defaultdict(list); [g[x["req"]].append(x["y"]) for x in al]; print("align requests",len(g),"with more than one call",sum(len(v)>1 for v in g.values()),"of these with mixed labels",sum(len(set(v))>1 for v in g.values() if len(v)>1)); print(collections.Counter((x["mur"],x["pi"],x["y"]) for x in al).most_common(12))
for s in T.SRC[1:]: print(s,collections.Counter((x["mur"],x["pi"],x["y"]) for x in I if x["src"]==s).most_common(12))
