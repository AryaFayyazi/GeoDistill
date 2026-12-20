# Equal read-out rule for every arm (method included): each arm takes its best development read-out (FIN metric).
# (a) chosen and scored on seeds 0,1,2 (optimistic for every arm alike); (b) chosen on seed 0 only, scored on seeds 1,2 (held-out seeds). Used development reads only.
import json, io, contextlib, numpy as np
import geo_fin as F
T = "/tmp/claude-1006/s/741388786272/scratchpad/t5d/"
AR = {"cl": ["gw", "ck", "ckx", "harm", "v32", "q4"], "gm": ["g5", "ck", "harm", "v32", "q4"], "qw": ["g5", "ck", "harm", "v32", "q4"]}  # ckx exists for Claude only
for tt, arms in AR.items():
    with contextlib.redirect_stdout(io.StringIO()): F.stage_config([tt], [arms], [0, 1, 2], "three", T + f"cfg_eq_{tt}.json")
    cfg = json.load(open(T + f"cfg_eq_{tt}.json")); A, st, n, ok = F.prepare(cfg, True, False); one = st.ones(); D = st.draws(4000, np.random.default_rng(9700))
    def best(a, sd):
        if a == "own": sd = (0,)
        z = {r: float(F.mean(st, F.fits(A, st, tt if a != "own" else "own", a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; return max(z, key=z.get)
    for lab, pick, score in (("(a) pick 012 score 012", (0, 1, 2), (0, 1, 2)), ("(b) pick 0 score 12", (0,), (1, 2))):
        P, B, ro = {}, {}, {}
        for a in arms + ["own"]:
            ro[a] = best(a, pick); sd = (0,) if a == "own" else score; t_ = "own" if a == "own" else tt
            ft = F.fits(A, st, t_, a, sd, F.ros(a)[ro[a]], n); P[a] = F.mean(st, ft, *one); B[a] = F.mean(st, ft, *D)
        m = arms[0]; print("##", tt, lab, "read-outs", ro)
        print("  ", m, {k: round(float(P[m][k][0]), 4) for k in ("total", "FE", "TSB")})
        for a in arms[1:] + ["own"]:
            d = {k: [round(float(P[m][k][0] - P[a][k][0]), 4)] + [round(float(x), 4) for x in np.percentile(B[m][k] - B[a][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}
            print("   -", a, round(float(P[a]["total"][0]), 4), d)
        if lab.startswith("(a)"):
            print("   per seed", m, [round(float(F.mean(st, F.fits(A, st, tt, m, (s,), F.ros(m)[ro[m]], n), *one)["total"][0]), 4) for s in (0, 1, 2)],
                  "best rival per seed", [round(max(float(F.mean(st, F.fits(A, st, tt, a, (s,), F.ros(a)[ro[a]], n), *one)["total"][0]) for a in arms[1:]), 4) for s in (0, 1, 2)])
