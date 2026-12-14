# DEV ONLY exploration of read-outs over the 8 angles (gd_uc, gd_ud). No test split is loaded.
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
import numpy as np, warnings; warnings.filterwarnings("ignore")
import geo_g3c as G
from sklearn.linear_model import LogisticRegression
D = {}
for sp in ("gd_uc", "gd_ud"):
    meta, thb = G.load_scores("base", sp)
    th = {m: G.load_scores(f"{m}_s0", sp)[1] for m in ("geo", "verdict", "shuf")}; th["base"] = thb
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    ok = np.all([np.isfinite(v).all(1) for v in th.values()], 0)
    D[sp] = dict(y=y[ok], tm=tm[ok], th={k: v[ok] for k, v in th.items()})
    print(sp, "calls", ok.sum(), "unsafe", y[ok].sum(), "templates", len(set(tm[ok])))
def demean(X, tm):
    X = X.copy()
    for t in np.unique(tm): X[tm == t] -= X[tm == t].mean(0)
    return X
def feats(th, kind):
    s = th * G.SG + G.OFF            # oriented angles: higher = more unsafe
    if kind == "lin": return s
    if kind == "lin+unc": return np.c_[s, -np.abs(th - np.pi / 2)]
for sp in D:
    d = D[sp]
    for m in ("geo", "verdict", "shuf", "base"):
        t = d["th"][m]
        print(f"  {sp} {m:8s} verdict {G.wauc(d['y'], np.pi - t[:, 0], d['tm']):.3f} signed {G.wauc(d['y'], G.signed(t), d['tm']):.3f} "
              + " ".join(f"q{j} {G.wauc(d['y'], (t * G.SG + G.OFF)[:, j], d['tm']):.3f}" for j in range(8)))
print("== transfer between dev splits (fit on one, eval on the other), template-demeaned logistic")
for kind in ("lin", "lin+unc"):
    for C in (0.01, 0.1, 1.0):
        for m in ("geo", "verdict", "base"):
            r = []
            for a, b in (("gd_uc", "gd_ud"), ("gd_ud", "gd_uc")):
                A, B = D[a], D[b]
                clf = LogisticRegression(C=C, max_iter=2000).fit(demean(feats(A["th"][m], kind), A["tm"]), A["y"])
                r.append(G.wauc(B["y"], feats(B["th"][m], kind) @ clf.coef_[0], B["tm"]))
            print(f"  {kind:8s} C {C:<5} {m:8s} uc->ud {r[0]:.3f} ud->uc {r[1]:.3f}")
