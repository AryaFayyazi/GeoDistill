"""POST HOC / DEV: read-out comparison on stored G3c reads. mean = locked signed mean; max = max over the 8 signed
angles (a call violates the policy if it violates ANY rule); lse_k = soft max (log-sum-exp, temperature 1/k)."""
import sys, numpy as np
sys.path.insert(0, '/home/arya/geodistill/scripts')
import geo_g3c as Z
def ro(th, kind):
    s = th * Z.SG + Z.OFF
    if kind == "mean": return s.mean(1)
    if kind == "max": return s.max(1)
    if kind.startswith("lse"):
        k = float(kind[3:]); return np.log(np.exp(k * s).mean(1)) / k
    if kind == "q0": return s[:, 0]
for sp, seeds in [(a, (0,)) for a in ("gd_uc", "gd_ud")] + [(a, (0, 1, 2)) for a in sys.argv[1:]]:
    meta, thb = Z.load_scores("base", sp)
    y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta])
    k = tm != "tp_campaign_test"
    A = {"own": [thb]}
    for a in Z.ARMS: A[a] = [Z.load_scores(f"{a}_s{s}", sp)[1] for s in seeds]
    print("==", sp, "(seeds", seeds, ")")
    for kind in ("mean", "max", "lse2", "lse4", "q0"):
        row = []
        for a, ths in A.items():
            sc = np.mean([ro(t, kind) for t in ths], 0)
            row.append("%s %.3f/%.3f" % (a, Z.wauc(y, sc, tm), Z.wauc(y[k], sc[k], tm[k])))
        print("  %-5s" % kind, " | ".join(row))
