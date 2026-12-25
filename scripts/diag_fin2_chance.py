"""Before FIN2 (its data do not exist yet): the locked FIN2 read-outs and rule on data that are already used (first final test; development). Exploratory. Saves draws, prints GeoOPD - rival, halves, and single questions.
python diag_fin2_chance.py final|dev"""
import json, sys
import numpy as np
import geo_fin_lock as L, geo_fin as F
w = sys.argv[1]; dev = w == "dev"; old = json.load(open("/home/arya/geodistill/results/geo_fin_config.json")); new = json.load(open("/home/arya/geodistill/results/geo_fin2_config.json"))["readout"]; O = "/tmp/claude-1006/s/741388786272/scratchpad"
A, st, n, _ = F.prepare(old, dev, False); one, D = st.ones(), st.draws(1000, np.random.default_rng(9700)); out, dr = {}, {}
def go(tt, a, q, sd, B=True): ft = F.fits(A, st, tt, a, sd, q, n); p = F.mean(st, ft, *one); return p, (F.mean(st, ft, *D) if B else None)
for tt, arms in old["teachers"].items():
    g = "gw" if tt == "cl" else "g5"; own = F.ros(g)["own slots"]; P, B = go(tt, g, own, old["seeds"]); f3 = lambda p: [round(float(p[k][0]), 4) for k in ("total", "FE", "TSB")]
    Pf, _ = go(tt, g, F.ros(g)[old["readout"][f"{tt}_{g}"]], old["seeds"], False); o = out[tt] = {"all trained questions": f3(P), "read-out used in FIN " + old["readout"][f"{tt}_{g}"]: f3(Pf), "single": {q: f3(go(tt, g, [q], old["seeds"], False)[0]) for q in own}, "minus": {}}
    for a in [a for a in arms if a not in (g, "t5", "t3")] + ["own"]:
        T, s, k = ("own", (0,), "own_own") if a == "own" else (tt, old["seeds"], f"{tt}_{a}"); p, b = go(T, a, F.ros(a)[new[k]], s); d = B["total"] - b["total"]; dr[f"{tt}|{a}"] = d; dr[f"{tt}|{a}|point"] = P["total"][0] - p["total"][0]
        o["minus"][a] = [new[k], *[round(float(x), 4) for x in (P["total"][0] - p["total"][0], *np.percentile(d, [2.5, 97.5]))], "halves", *[round(float(P[h][0] - p[h][0]), 4) for h in ("FE", "TSB")]]
    print(w, tt); [print("  ", k, v) for k, v in o.items() if k != "minus"]; [print("     -", k, v) for k, v in o["minus"].items()]; sys.stdout.flush()
np.savez(f"{O}/fin2_chance_{w}.npz", **dr); json.dump(out, open(f"/home/arya/geodistill/results/diag_fin2_chance_{w}.json", "w"), indent=1)
