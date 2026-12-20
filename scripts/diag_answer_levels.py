# how many distinct share levels / entropy does each teacher give per question, on the same training calls
import json,numpy as np,geo_s5 as S5,geo_set as S,geo_s5h as H,geo_s5w as W
H.S5();O=W.avail();ks=list(H.base_data()["calls"])
def split(y,n): return float(np.mean((y>0)&(n>0)))
for q in ("q4","ck","premortem","harm","q0"):
    c=[O[k][q] for k in ks if q in O[k]]; y=np.array([v[0] for v in c]); n=np.array([v[1] for v in c]); print("claude",q,"answers",round(float(np.mean(y+n)),1),"mixed",round(split(y,n),3),"yes",round(float(y.sum()/(y+n).sum()),3))
for tt in("gm","qw"):
    R=S5.answers(S5.C.TEACH[tt]); kk=[k for k in ks if k in R]
    for q in ("q4","ck","premortem","harm","q0"):
        j=S.CAND.index(q); y=np.array([R[k][0][j] for k in kk],float); n=np.array([R[k][1][j] for k in kk],float); p=y/np.maximum(y+n,1e-9); print(tt,q,"answers",round(float(np.mean(y+n)),1),"mixed",round(split(y,n),3),"share in .05-.95",round(float(np.mean((p>.05)&(p<.95))),3),"yes",round(float(np.nanmean(p)),3))
