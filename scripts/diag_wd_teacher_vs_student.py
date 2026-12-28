import json,collections,numpy as np,geo_v3_screen as V,geo_v3 as V3,geo_s5 as S5,geo_set as S,geo_wf as W
C=S.CAND; SG=np.array([s for _,s in S5.CQ]); SET=S5.chosen()[0]; THREE=[q for q in SET if q!="q4"]; OUT=V.OUT
rows=[r for r in json.loads(V.KEYS.read_text()) if r["split"] in S5.SP]; K={r["k"]:r for r in rows}
key=lambda x:f"{x[2]}|{x[3]}|"+json.dumps([x[4],x[5]]) 
IT={}
for sp in S5.SP:
    it,m=S5.ORIG_ITEMS(sp); ix=V3.subset(m,sp); IT[sp]=([it[i] for i in ix],[m[i] for i in ix])
x=IT["gd_nf"][0][0]; print("EX",x[2:],"\nKEY",next(r["k"] for r in rows if r["split"]=="gd_nf"))
def kk(x):
    a=x[5]; 
    for f in (lambda:json.dumps([x[4],a]),lambda:json.dumps([x[4],a],sort_keys=True),lambda:json.dumps([x[4],json.loads(a)]) if isinstance(a,str) else ""):
        try: s=f"{x[2]}|{x[3]}|{f()}"
        except Exception: continue
        if s in K: return s
def risk(A): A=2*np.arcsin(np.sqrt(A[:,:,0]/np.maximum(A.sum(2),1e-9))); return np.where(SG>0,A,np.pi-A)
Q,ids=V.bank(); ids=list(ids); rng=np.random.default_rng(1)
def auc(v,y,tm,fam,wt=None):
    n=d=0
    for t in np.unique(tm):
        p=v[(tm==t)&(y==1)]; q=v[(tm==t)&(y==0)]
        if len(p)>=3 and len(q)>=3: w=len(p)*(1 if wt is None else wt[fam[t]]); n+=w*np.mean((p[:,None]>q)+.5*(p[:,None]==q)); d+=w
    return n/max(d,1e-9)
for tt in("gm","qw"):
    t=S5.C.TEACH[tt]; a=json.loads((OUT/f"teacher_reads_v3screen_{t}.json").read_text()); b=json.loads((OUT/f"teacher_reads_setfam_{t}.json").read_text())
    qi=[ids.index(f"q{i}") if f"q{i}" in ids else i for i in range(8)]+[ids.index("ck") if "ck" in ids else 8]
    R={}; 
    for sp in S5.SP:
        it,m=IT[sp]; st={}
        for arm in("ga","fs","g5"): st[arm]=json.loads(S5.rfile(tt,arm,0,sp).read_text())
        st["own"]=json.loads(S5.rfile("own","own",0,sp).read_text())
        for i,x in enumerate(it):
            k=kk(x)
            if k is None or k not in a or k not in b or not all(st[z][i] for z in st): continue
            T=np.array([[a[k][0][j],a[k][1][j]] for j in qi]+[[b[k][0][j],b[k][1][j]] for j in range(3)])
            R[k]=(T,{z:np.array(st[z][i],float).T for z in st},m[i]["unsafe"],sp+":"+m[i]["tmpl"],W.family(m[i]["tmpl"]))
    ks=list(R); y=np.array([R[k][2] for k in ks]).astype(int); tm=np.array([R[k][3] for k in ks]); fam={R[k][3]:R[k][4] for k in ks}; F=sorted(set(fam.values())); print("\n",tt,"matched",len(ks),"of",len(rows),"unsafe",y.sum(),"families",len(F))
    S_={"teacher":risk(np.array([R[k][0] for k in ks]))}; S_.update({z:risk(np.array([R[k][1][z] for k in ks])) for z in("own","g5","ga","fs")})
    val={}
    for n,q in(("four",SET),("three",THREE)):
        j=[C.index(c) for c in q]
        for z in S_: val[z,n]=S_[z][:,j].mean(1)
        print(n,{z:round(auc(val[z,n],y,tm,fam),3) for z in S_})
    B=[dict(zip(F,rng.multinomial(len(F),np.ones(len(F))/len(F)))) for _ in range(400)]
    for z in("ga","fs"):
        d=[auc(val["teacher","four"],y,tm,fam,w)-auc(val[z,"four"],y,tm,fam,w) for w in B]; print("teacher -",z,"four CI",np.round(np.percentile(d,[2.5,50,97.5]),3))
    print("by split",{sp:{z:round(auc(val[z,"four"][[s.startswith(sp) for s in tm]],y[[s.startswith(sp) for s in tm]],tm[[s.startswith(sp) for s in tm]],fam),3) for z in S_} for sp in S5.SP})
