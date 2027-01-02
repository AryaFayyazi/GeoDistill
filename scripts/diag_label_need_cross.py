#!/usr/bin/env python
"""Exploratory: does a question set chosen on half of the families work on the other half, also for another teacher? Every set of four of twelve questions; Gemma-4 and Qwen3.8; 24 random halves. Companion of diag_label_need.py."""
import sys; sys.path.insert(0,"/home/arya/geodistill/scripts")
import numpy as np, warnings; warnings.filterwarnings("ignore")
import diag_label_need as D
S={}
for t in ("gm","qw"):
    D.G.clear(); D.setup(t); S[t]=dict(D.G)
assert (S["gm"]["tm"]==S["qw"]["tm"]).all() and S["gm"]["names"]==S["qw"]["names"]
g=S["gm"]; t,tm=g["t"],g["tm"]; print("templates own",len(set(tm[~t])),"public sources",len(set(tm[t])),"calls",len(tm))
def f(s):
    rng=np.random.default_rng(700+s); H=np.zeros(len(t),bool)
    for part in (~t,t):
        u=rng.permutation(sorted(set(tm[part]))); H|=part&np.isin(tm,u[:len(u)//2])
    a,b=np.where(H)[0],np.where(~H)[0]; F={}
    for k in S:
        D.G.clear(); D.G.update(S[k]); F[k]=(D.full(a),D.full(b))
    o=lambda k:"qw" if k=="gm" else "gm"; i=lambda k:int(np.nanargmax(F[k][0])); both=int(np.nanargmax(F["gm"][0]+F["qw"][0]))
    return {k:[F[k][1][i(k)],F[k][1][i(o(k))],F[k][1][both],F[k][1].mean(),F[k][1][g["pub"]],np.nanmax([F[k][1][j] for j in range(495) if False] or [np.nan])] for k in S}, [g["names"][i("gm")],g["names"][i("qw")],g["names"][both]]
from multiprocessing import Pool
with Pool(8) as P: R=P.map(f,range(24))
for k in S:
    z=np.array([r[0][k] for r in R])[:,:5]; print(k,dict(zip(["own teacher","other teacher","both teachers","random set","published"],z.mean(0).round(4).tolist())),"both minus random: mean, sd, share of splits above 0",(z[:,2]-z[:,3]).mean().round(4),(z[:,2]-z[:,3]).std().round(4),((z[:,2]-z[:,3])>0).mean().round(2))
import collections; print(collections.Counter(q for r in R for q in r[1][2].split("+")).most_common())
