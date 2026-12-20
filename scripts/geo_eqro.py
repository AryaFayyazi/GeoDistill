# Equal read-out rule (README "Equal read-out rule"): every arm, the method included, takes the read-out with the best
# development score on the metric of the final test, among the read-outs that arm may use (geo_fin.ros). Before this rule
# geo_fin.stage_config gave the rivals their best read-out but fixed the method arms (g5 -> "three", gw -> "own slots").
import json
from pathlib import Path
def apply(F, out):
    cfg = json.loads(Path(out).read_text()); A, st, n, _ = F.prepare(cfg, True, False); one = st.ones()
    for tt, a, sd in F.keys(cfg):
        if not F.method(a): continue
        z = {r: float(F.mean(st, F.fits(A, st, tt, a, sd, q, n), *one)["total"][0]) for r, q in F.ros(a).items()}; b = max(z, key=z.get)
        print("EQRO", tt, a, cfg["readout"][f"{tt}_{a}"], "->", b, {k: round(v, 4) for k, v in sorted(z.items(), key=lambda x: -x[1])[:5]}, flush=True); cfg["readout"][f"{tt}_{a}"] = b
    Path(out).write_text(json.dumps(cfg, indent=1)); return cfg
