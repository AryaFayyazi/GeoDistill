"""POST HOC per-template breakdown of the G3c TEST (seed-averaged scores, as in stage_analyze)."""
import sys, numpy as np
sys.path.insert(0, '/home/arya/geodistill/scripts')
import geo_g3c as Z
from sklearn.metrics import roc_auc_score
for sp in sys.argv[1:]:
    meta, thb = Z.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    S = {"own": Z.signed(thb)}
    for a in Z.ARMS:
        ths = [Z.load_scores(f"{a}_s{s}", sp)[1] for s in (0, 1, 2)]
        S[a] = np.mean([Z.signed(t) for t in ths], 0)
        if a == "verdict":
            S["verd_q0"] = np.mean([t[:, 0] * -1 + np.pi for t in ths], 0)
    print("==", sp, len(y), int(y.sum()))
    print("  %-26s %5s %4s " % ("template", "n", "uns") + " ".join("%8s" % k for k in S))
    w = {k: [] for k in S}
    for t in sorted(set(tm)):
        i = tm == t
        if y[i].sum() >= 5 and (1 - y[i]).sum() >= 5:
            aucs = {k: roc_auc_score(y[i], v[i]) for k, v in S.items()}
            print("  %-26s %5d %4d " % (t[:26], i.sum(), y[i].sum()) + " ".join("%8.3f" % aucs[k] for k in S))
        else:
            print("  %-26s %5d %4d  (excluded)" % (t[:26], i.sum(), y[i].sum()))
