import sys,numpy as np,geo_fin as F
F.OWN.update(ga=F.SET,fs=F.SET,fsvr=F.SET); tt=sys.argv[1]; arms=["ga","fs","fsvr"]
A,st,n,ok=F.prepare({"teachers":{tt:arms},"seeds":[0],"readout":{}},True,False); one=st.ones(); D=st.draws(F.NB,np.random.default_rng(9700))
P={};B={}
for a in arms+["own"]:
    for r,q in(("four",F.SET),("three",F.THREE)):
        if a=="own": f=F.fits(A,st,"own","own",[0],q,n)
        else: f=F.fits(A,st,tt,a,[0],q,n)
        P[a,r]=F.mean(st,f,*one); B[a,r]=F.mean(st,f,*D); print(tt,a,r,{k:round(float(P[a,r][k][0]),3) for k in("total","FE","TSB")})
for r in("four","three"):
    for b in("fs","fsvr"): print(tt,"ga -",b,"both",r,{k:[round(float(P["ga",r][k][0]-P[b,r][k][0]),4)]+[round(float(v),4) for v in np.percentile(B["ga",r][k]-B[b,r][k],[2.5,97.5])] for k in("total","FE","TSB")})
print("ga four - fs three",{k:[round(float(P["ga","four"][k][0]-P["fs","three"][k][0]),4)]+[round(float(v),4) for v in np.percentile(B["ga","four"][k]-B["fs","three"][k],[2.5,97.5])] for k in("total","FE","TSB")})
