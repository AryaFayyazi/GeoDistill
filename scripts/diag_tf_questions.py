"""TF, after the result (exploratory, development rows only): each question alone and leave-one-out, by source; and whether the angle student adds to a text student"""
import sys; sys.argv=["x"]
import numpy as np, geo_tf as M, geo_fin as F
arms=["fa","fj","wa","wb","gw","fs","seqkd4","soda4","gad4"]
A,st,n,ok=F.prepare({"teachers":{"cl":arms},"seeds":[0],"readout":{}},True,False); one=st.ones(); dr=st.draws(F.NB,np.random.default_rng(9700))
print("own",M.SET,"CAND",F.CAND,"n",n,flush=True)
S=lambda f,o=one: F.mean(st,f,*o)
def fmt(p): return " ".join(f"{k}={float(v[0]):.3f}" for k,v in p.items())
for a in arms:
    for r,q in F.ros(a).items(): print("Q",a,r,fmt(S(F.fits(A,st,"cl",a,[0],q,n))),flush=True)
# sums of two students: same number of students in every pair
def pair(a,ra,b,rb):
    ja=[F.CAND.index(q) for q in ra]; jb=[F.CAND.index(q) for q in rb]
    return [st.fit({u:(A["cl",a,0,u][:,ja].mean(1)+A["cl",b,0,u][:,jb].mean(1))/2 for u in n})]
own,h=list(M.SET),["harm"]; Z={}
for a,ra,b,rb,l in [("fs",h,"fj",own,"fs harm + fj own"),("fs",h,"fa",own,"fs harm + fa own"),("fs",h,"fs",own,"fs harm + fs own (same student)"),("fs",h,"gad4",h,"fs harm + gad harm"),("fs",h,"seqkd4",own,"fs harm + seqkd own"),("fs",h,"gad4",own,"fs harm + gad own"),("fj",h,"fj",own,"fj harm + fj own (same student)")]:
    f=pair(a,ra,b,rb); Z[l]=(S(f),S(f,dr)); print("PAIR",l,fmt(Z[l][0]),flush=True)
def d(x,y): return {k:[round(float(v),3) for v in (Z[x][0][k][0]-Z[y][0][k][0],*np.percentile(Z[x][1][k]-Z[y][1][k],[2.5,97.5]))] for k in("total","FE","TSB")}
for y in list(Z)[1:6]: print("DIFF fs harm + fj own  -,",y,d("fs harm + fj own",y))
