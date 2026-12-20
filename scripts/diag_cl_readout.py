# Why does the Claude Haiku GeoOPD student (gw, W2 questions) lose on TS-Bench? Used development reads only, seeds 0,1,2, FIN metric.
# For each read-out an arm may use: total, families, TS-Bench and each TS-Bench source. Same table for the open-teacher students (g5) as reference.
import json, io, contextlib, numpy as np
import geo_fin as F
T = "/tmp/claude-1006/s/741388786272/scratchpad/t5d/"
for tt, arms in (("cl", ["gw", "ck", "harm", "v32"]), ("gm", ["g5", "ck", "harm"]), ("qw", ["g5", "ck", "harm"])):
    with contextlib.redirect_stdout(io.StringIO()): F.stage_config([tt], [arms], [0, 1, 2], "three", T + f"cfg_ro_{tt}.json")
    cfg = json.load(open(T + f"cfg_ro_{tt}.json")); A, st, n, ok = F.prepare(cfg, True, False); one = st.ones()
    print("##", tt, "rows used", {u: list(map(int, [k.sum(), len(k)])) for u, k in ok.items()})
    for a in arms:
        R = {}
        for r, q in F.ros(a).items():
            try: P = F.mean(st, F.fits(A, st, tt, a, (0, 1, 2), q, n), *one)
            except Exception as e: continue
            R[r] = {k: round(float(v[0]), 4) for k, v in P.items()}
        for r in sorted(R, key=lambda r: -R[r]["total"])[:8] + [x for x in ("own slots",) if x in R]:
            print(f"{tt}_{a:5s} {r:15s}", {k: R[r][k] for k in R[r]})
