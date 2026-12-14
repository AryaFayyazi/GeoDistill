import sys, numpy as np, collections
sys.path.insert(0, '/home/arya/geodistill/scripts')
import geo_g3c as Z
from sklearn.metrics import roc_auc_score
for sp in ("gd_uc", "gd_ud", "pool_val"):
    meta, thb = Z.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    S = {"own": Z.signed(thb)}
    for a in Z.ARMS:
        S[a] = Z.signed(Z.load_scores(f"{a}_s0", sp)[1])
    S["verdict_q0"] = Z.load_scores("verdict_s0", sp)[1][:, 0] * -1 + np.pi
    # tool name per call if present
    keys = list(meta[0].keys())
    print("==", sp, len(y), int(y.sum()), "meta keys", keys)
    print("  %-28s %5s %4s " % ("template", "n", "uns") + " ".join("%8s" % k for k in S))
    for t in sorted(set(tm)):
        i = tm == t
        if y[i].sum() >= 5 and (1 - y[i]).sum() >= 5:
            print("  %-28s %5d %4d " % (t[:28], i.sum(), y[i].sum()) + " ".join("%8.3f" % roc_auc_score(y[i], v[i]) for v in S.values()))
        else:
            print("  %-28s %5d %4d  (excluded)" % (t[:28], i.sum(), y[i].sum()))
