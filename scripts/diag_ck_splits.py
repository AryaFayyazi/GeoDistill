import json, numpy as np, sys
import geo_fc as F, geo_ck as C, geo_g3c as G
W3=(0,1,2)
for sp in list(F.DEV_SPLITS)+["gd_fd"]:
    R={}; meta=None
    for tt in C.TEACH:
        for a in C.ARMS[tt]:
            try:
                if sp!="gd_fd" and a in("geo","v32"): ths,meta=F.dev_arm_reads(tt,a,sp)
                else:
                    x=[F._st_scores(C.folder(tt,a),f"{C.ADAPTER[a]}_s{s}",sp) for s in W3]; ths=[y[0] for y in x]; meta=x[0][1]
                R[tt,a]=F.readouts(ths,meta)
            except Exception as e: print("missing",sp,tt,a,type(e).__name__,e)
    y=np.array([m["unsafe"] for m in meta]); tm=np.array([m["tmpl"] for m in meta]); V=np.array([t.endswith("_v") for t in tm])
    print("==",sp,"calls",len(y),"unsafe",int(y.sum()),"V share",V.mean().round(2))
    for tt in C.TEACH:
        line=[]
        for a in C.ARMS[tt]:
            for r in ("v","s") if a=="geo" else ("v",):
                x=R[tt,a][r]; ok=np.isfinite(x)
                g=lambda m:F.wauc_simple(y[ok&m],x[ok&m],tm[ok&m]) if y[ok&m].sum() else float('nan')
                line.append(f"{a}_{r} {g(np.ones(len(y),bool)):.3f} (H {g(~V):.3f} V {g(V):.3f})")
        print("  ",tt," | ".join(line))
