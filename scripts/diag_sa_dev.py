"""SA plan, post hoc (run with SZ=06), development rows only: 0.6B students, mean of the two teachers; settings chosen (a) by the HS2 rule, (b) without labels by the lowest own validation loss with the read-out fixed to the four trained questions"""
import json, sys, numpy as np
sys.path.insert(0,"/home/arya/geodistill/scripts")
import geo_hs2 as X, geo_fin as F
from pathlib import Path
S5,H=X.S5,X.H; f0=H._f; SZ="06"; lab={f"{a} {lr} {ep}":(a,SZ+X.tag(lr,ep)) for a in("ga","fs","fsvr") for lr,ep in X.GRID}
F.OWN.update({l:F.SET for l in lab}); S5.folder=lambda tt,arm:f0(tt,"".join(lab[arm])) if arm in lab else f0(tt,arm)
S5.rfile=lambda tt,arm,s,su:S5.C.ST/"s5own06"/f"s5_read_s{s}_{su}.json" if tt=="own" else S5.folder(tt,arm)/f"s5_read_s{s}_{su}.json"
V={}
for t in("gm","qw"):
    A,st,n,ok=F.prepare({"teachers":{t:list(lab)},"seeds":[0],"readout":{}},True,False); one=st.ones(); D=st.draws(F.NB,np.random.default_rng(9700))
    ro=lambda a:{r:F.fits(A,st,t,a,[0],q,n) for r,q in F.ros(a).items()}
    Z={a:ro(a) for a in lab}; M={a:{r:F.mean(st,f,*one)["total"][0] for r,f in z.items()} for a,z in Z.items()}
    vl={}
    for a in lab:
        if a.startswith("fsvr"): continue
        L=json.loads((S5.folder(t,a)/"g3c_geo_s0_log.json").read_text()); vl[a]=min(e["val"] for e in L["log"])
    for mode in("dev","free","fixed"):
        for m in("ga","fs","fsvr"):
            c=[a for a in lab if a.split()[0]==m]
            if mode=="dev": a=max(c,key=lambda a:max(M[a].values())); r=max(M[a],key=M[a].get)
            elif mode=="free": b=min((x for x in vl if x.split()[0]==("ga" if m=="ga" else "fs")),key=vl.get); a=m+b[b.index(" "):]; r="own slots" if "own slots" in M[a] else "the set"
            else: a=m+" 1e-4 2"; r="own slots" if "own slots" in M[a] else "the set"
            V[mode,t,m]=(float(M[a][r]),F.mean(st,Z[a][r],*D)["total"]); print(mode,t,m,a,r,round(V[mode,t,m][0],4))
        V[mode,t,"own"]=None
    print(t,"read-outs",list(F.ros("ga 1e-4 2")))
def ci(x,b): l,h=np.percentile(b,[2.5,97.5]); return [round(float(v),4) for v in(x,min(l,2*x-h),max(h,2*x-l))]
for mode in("dev","free","fixed"):
    for m in("fs","fsvr"):
        x=[V[mode,t,"ga"][0]-V[mode,t,m][0] for t in("gm","qw")]; b=[V[mode,t,"ga"][1]-V[mode,t,m][1] for t in("gm","qw")]; print("LEAD",mode,m,[round(v,4) for v in x],"mean",ci(np.mean(x),np.mean(b,0)))
