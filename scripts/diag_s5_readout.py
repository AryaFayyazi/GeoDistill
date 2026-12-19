import sys,json,itertools,numpy as np,io,contextlib
sys.path.insert(0,T:="/home/arya/geodistill/scripts")
with contextlib.redirect_stdout(io.StringIO()): exec(open(T+"/s5_indep.py").read())
js=[C.index(q) for q in R["set"]]; qn=R["set"]
def score(D3,cols,agg):
    f=lambda s:agg(D3[s][:,cols]); F={s:fam(s,f(s)) for s in SP}; E={**ext("ex",f("ex")),**ext("ax",f("ax"))}; B=tsb(f("tsb")); a=[np.mean(list(x.values())) for x in (F,E,B)]; return [round(float(v),3) for v in (np.mean(a),*a)]
def pr(t): return (1-np.cos(t))/2
def lo(t): p=np.clip(pr(t),.005,.995); return np.log(p/(1-p))
AG={"mean angle":lambda x:x.mean(1),"mean prob":lambda x:pr(x).mean(1),"mean logit":lambda x:lo(x).mean(1),"max":lambda x:x.max(1)+1e-3*x.mean(1),"top2 mean":lambda x:np.sort(x,1)[:,-2:].mean(1),"top3 mean":lambda x:np.sort(x,1)[:,-3:].mean(1),"L2 of angles":lambda x:np.sqrt((x**2).mean(1)),"L4 of angles":lambda x:((x**4).mean(1))**.25,"median":lambda x:np.median(x,1)}
for t in S5.TT:
    G5={s:D[t,"g5",s] for s in SU}; print("\n==",t,"g5: total FAM EXT TSB")
    for n,a in AG.items(): print(f"  {n:14s}",score(G5,js,a))
    print("  single heads:"); [print("    ",q,score(G5,[j],lambda x:x[:,0])) for q,j in zip(qn,js)]
    print("  leave one out:"); [print("    -",q,score(G5,[j for j in js if j!=k],lambda x:x.mean(1))) for q,k in zip(qn,js)]
    print("  rivals, same aggregators over the set:"); [print("    ",a,{n:score({s:D[t,a,s] for s in SU},js,f) for n,f in list(AG.items())[:1]+list(AG.items())[3:5]}) for a in ("harm","ck","q4","g8")]
    print("  harm student own slot",score({s:D[t,"harm",s] for s in SU},[C.index("harm")],lambda x:x[:,0]))
print("\nuntrained"); [print("  ",n,score({s:D["own","own",s] for s in SU},js,a)) for n,a in AG.items()]
