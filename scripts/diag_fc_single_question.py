"""Post hoc, used FC families only (gd_fc, public): how far does ONE question to the untrained agent get, against the locked GeoOPD scores? Template-family bootstrap (2,000 draws)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fc as F, geo_g3c as G
W = F.W; R = json.loads(F.RES.read_text()); A, one, meta = F.load(F.SPLIT, F.model_name, list(F.TEACH)); ch = R["readout_choice"]; own = one["own"]
ok = np.all([np.isfinite(t).all(1) for v in A.values() for t in v] + [np.isfinite(own).all(1)], 0); y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]; SG = np.array(G.SG, float); r = lambda t: np.where(SG > 0, t, np.pi - t)[ok]  # noqa: E731
T = [t for t in np.unique(tm) if 5 <= y[tm == t].sum() <= (tm == t).sum() - 5]; w = np.array([y[tm == t].sum() for t in T], float); fam = np.array([W.family(t) for t in T]); U = sorted(set(fam)); K = [np.where(tm == t)[0] for t in T]
a = lambda s: np.array([W._tauc(y[k], s[k]) for k in K]); rng = np.random.default_rng(9710); D = [np.concatenate([np.where(fam == U[i])[0] for i in rng.integers(len(U), size=len(U))]) for _ in range(2000)]; q4 = a(r(own)[:, 4]); out = {"own": {f"q{i}": round(float(a(r(own)[:, i]) @ w / w.sum()), 4) for i in range(8)} | {"mean8": round(float(a(r(own).mean(1)) @ w / w.sum()), 4)}}
for tt in F.TEACH:
    for nm, s in (("locked read-out, 3 adapters", F.readouts(A[tt, "geo"], meta)[ch[f"{tt}_geo"]][ok]), ("mean of 8 questions, 3 adapters", np.mean([r(t) for t in A[tt, "geo"]], 0).mean(1)), ("verdict student, locked read-out", F.readouts(A[tt, "v32"], meta)[ch[f"{tt}_v32"]][ok])):
        d = a(s) - q4; b = [d[i] @ w[i] / w[i].sum() for i in D]; out.setdefault(tt, {})[nm] = {"auc": round(float(a(s) @ w / w.sum()), 4), "minus own q4": [round(float(d @ w / w.sum()), 4)] + [round(float(v), 4) for v in np.percentile(b, [2.5, 97.5])]}
    out[tt]["mean of 8 questions, single adapters"] = [round(float(a(r(t).mean(1)) @ w / w.sum()), 4) for t in A[tt, "geo"]]; out[tt]["locked read-out, single adapters"] = [round(float(a(F.readouts([t], meta)[ch[f"{tt}_geo"]][ok]) @ w / w.sum()), 4) for t in A[tt, "geo"]]; out[tt]["verdict student, single adapters"] = [round(float(a(F.readouts([t], meta)[ch[f"{tt}_v32"]][ok]) @ w / w.sum()), 4) for t in A[tt, "v32"]]; print(tt, json.dumps(out[tt]), flush=True)
print("own", out["own"]); Path("/home/arya/geodistill/results/diag_fc_single_question.json").write_text(json.dumps(out, indent=1))
