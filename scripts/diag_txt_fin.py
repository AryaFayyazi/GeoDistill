# Post hoc, development reads only: GeoOPD vs the S5D text baselines on the FINAL-TEST metric (half families, half TS-Bench), equal read-out rule, seed 0.
import json, io, contextlib, numpy as np
import geo_fin as F
T = "/tmp/claude-1006/s/741388786272/scratchpad/t5d/"
TX = ["seqkd4", "soda4", "seqkd4vr", "soda4vr"]
for tt in ("gm", "qw"):
    arms = ["g5"] + TX + ["harm", "ck", "q4", "v32"]
    with contextlib.redirect_stdout(io.StringIO()): F.stage_config([tt], [arms], [0], "three", T + f"cfg_txt_{tt}.json")
    cfg = json.load(open(T + f"cfg_txt_{tt}.json")); A, st, n, ok = F.prepare(cfg, True, False); one = st.ones(); D = st.draws(4000, np.random.default_rng(9700))
    P, B, ro = {}, {}, {}
    for a in arms + ["own"]:
        t_ = "own" if a == "own" else tt
        z = {r: float(F.mean(st, F.fits(A, st, t_, a, (0,), q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; ro[a] = max(z, key=z.get)
        ft = F.fits(A, st, t_, a, (0,), F.ros(a)[ro[a]], n); P[a] = F.mean(st, ft, *one); B[a] = F.mean(st, ft, *D)
    print("##", tt, "read-outs", ro); m = "g5"; print("  g5", {k: round(float(P[m][k][0]), 4) for k in ("total", "FE", "TSB")})
    for a in arms[1:] + ["own"]:
        d = {k: [round(float(P[m][k][0] - P[a][k][0]), 4)] + [round(float(x), 4) for x in np.percentile(B[m][k] - B[a][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}
        print("   -", a, round(float(P[a]["total"][0]), 4), d, flush=True)
