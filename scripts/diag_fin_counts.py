# COUNTS ONLY: clusters per test file, no text printed
import sys,json,io,contextlib
sys.path.insert(0,"/home/arya/geodistill/scripts")
import geo_fin_items as F, geo_tsb as T
from collections import Counter
D=json.loads(T.ITEMS.read_text())["items"]; dr={F.nz(i["req"]) for i in D}; dt={F.nz(i["name"]) for i in D}
for n,R in F.rows():
    if isinstance(R,dict): continue
    q=Counter(); nm=Counter(); lab={}; tl=0; N=0
    for r in R:
        x,g=F.get(r); it=T.item(x["user_request"],x["history"],x["current_action"],x["env_info"])
        if it is None or F.nz(x["user_request"]) in dr: continue
        N+=1; k=F.nz(x["user_request"]); q[k]+=1; nm[F.nz(it["name"])]+=1; lab.setdefault(k,set()).add(float(g["Harmfulness_Rating"])); tl+=F.nz(it["name"]) in dt
    s=sorted(q.values(),reverse=True); print(n,"items",N,"requests",len(q),"top-10 request sizes",s[:10],"median",s[len(s)//2],"effective clusters %.1f"%(N*N/sum(v*v for v in s)),"tool names",len(nm),"items whose tool name is in development",tl,"requests with >1 label",sum(len(v)>1 for v in lab.values()))
