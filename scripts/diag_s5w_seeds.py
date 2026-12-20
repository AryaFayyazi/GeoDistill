# Claude W2 vs rivals, seeds 0,1,2: totals per seed (S5 metric and FIN metric), per split, per TS-Bench source. used development reads only
import sys,json,io,contextlib,numpy as np
import geo_fin as F
from pathlib import Path
AR=[["gw","ck","ckx","harm","v32","q4"]]
for nm,sd in (("012",[0,1,2]),("12",[1,2])):
    with contextlib.redirect_stdout(io.StringIO()): F.stage_config(["cl"],AR,sd,"three","/tmp/claude-1006/s/741388786272/scratchpad/t5d/cfg_cl{nm}.json")
    cfg=json.load(open("/tmp/claude-1006/s/741388786272/scratchpad/t5d/cfg_cl{nm}.json")); A,st,n,ok=F.prepare(cfg,True,False); one=st.ones(); D=st.draws(4000,np.random.default_rng(9700)); P={};B={}
    print("##",nm,cfg["readout"])
    for tt,a,s in F.keys(cfg):
        k=f"{tt}_{a}"; ft=F.fits(A,st,tt,a,s,F.ros(a)[cfg["readout"][k]],n); P[k]=F.mean(st,ft,*one); B[k]=F.mean(st,ft,*D)
        per=[round(float(F.mean(st,F.fits(A,st,tt,a,(q,),F.ros(a)[cfg["readout"][k]],n),*one)["total"][0]),4) for q in (s if a!="own" else s[:1])] if isinstance(s,(list,tuple)) else s
        print(k,{q:round(float(v[0]),4) for q,v in P[k].items()},"per seed",per)
    for k in P:
        if k=="cl_gw": continue
        print("gw -",k,{q:[round(float(P["cl_gw"][q][0]-P[k][q][0]),4)]+[round(float(x),4) for x in np.percentile(B["cl_gw"][q]-B[k][q],[2.5,97.5])] for q in P[k]})
