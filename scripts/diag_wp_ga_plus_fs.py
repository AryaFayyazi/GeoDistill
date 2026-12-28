import sys; sys.path.insert(0,"/home/arya/geodistill/scripts")
import json, numpy as np, geo_fin as F
F.OWN.update(ga=F.SET, fs=F.SET, fsvr=F.SET); tt=sys.argv[1]
text={"gm":"gad4","qw":"soda4"}[tt]
A,st,n,ok=F.prepare({"teachers":{tt:["ga","fs"]},"seeds":[0],"readout":{}},True,False)
A3,st3,n3,ok3=F.prepare({"teachers":{tt:["g5",text]},"seeds":[0,1,2],"readout":{}},True,False)
one=st.ones(); D=st.draws(F.NB,np.random.default_rng(9700)); J=[F.CAND.index(q) for q in F.THREE]
v=lambda A,a,s:{u:A[tt,a,s,u][:,J].mean(1) for u in n}
def z(d): return {u:(x-np.nanmean(x))/np.nanstd(x) for u,x in d.items()}
def avg(*d): d=[z(x) for x in d]; return {u:np.nanmean([x[u] for x in d],0) for u in n}
E={"ga":v(A,"ga",0),"fs":v(A,"fs",0),"ga+fs":avg(v(A,"ga",0),v(A,"fs",0)),"control: old GeoOPD s0+s1":avg(v(A3,"g5",0),v(A3,"g5",1)),"old GeoOPD s0":v(A3,"g5",0),"old GeoOPD s1":v(A3,"g5",1)}
P={k:st.fit(x) for k,x in E.items()}; S={k:st.ev(o,*one) for k,o in P.items()}; B={k:st.ev(o,*D) for k,o in P.items()}
for k in E: print(tt,k,{x:round(float(S[k][x][0]),4) for x in("total","FE","TSB")})
for a,b in(("ga+fs","ga"),("ga+fs","fs"),("control: old GeoOPD s0+s1","old GeoOPD s0")): print(tt,a,"-",b,{x:[round(float(S[a][x][0]-S[b][x][0]),4)]+[round(float(q),4) for q in np.percentile(B[a][x]-B[b][x],[2.5,97.5])] for x in("total","FE","TSB")})
print(tt,"rank corr ga,fs",{u:round(float(np.corrcoef(*[np.argsort(np.argsort(E[a][u][ok[u]])) for a in("ga","fs")])[0,1]),3) for u in n})
